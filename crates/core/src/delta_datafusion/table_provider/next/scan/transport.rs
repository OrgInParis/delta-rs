//! Transport the native, already planned scan. No file discovery or snapshot
//! advancement occurs while decoding; the child retains its exact file groups.
//!
//! DataFusion's Parquet encoder does not know everything that a Delta scan sets on its child:
//! it refuses the Delta expression adapter and leaves virtual columns out. [`DeltaScanExec`]
//! therefore encodes its child itself, in the form of [`portable_input`], and
//! [`ScanTransport::restore`] sets these parts again.
use std::{
    collections::{HashMap as WireMap, HashSet, VecDeque},
    sync::Arc,
};

use arrow_schema::{FieldRef, SchemaRef};
use dashmap::DashMap;
use datafusion::{
    common::{
        ColumnStatistics, DataFusionError, HashMap, Result,
        tree_node::{Transformed, TreeNode},
    },
    datasource::physical_plan::ParquetSource,
    execution::TaskContext,
    physical_expr::{conjunction_opt, split_conjunction},
    physical_plan::{ExecutionPlan, metrics::ExecutionPlanMetricsSet},
    prelude::Expr,
};
use datafusion_datasource::{
    TableSchema,
    file::FileSource,
    file_scan_config::{FileScanConfig, FileScanConfigBuilder},
    source::DataSourceExec,
};
use datafusion_proto::{bytes::Serializeable, generated::datafusion_common::ColumnStats};
use delta_kernel::{ExpressionRef, schema::SchemaRef as KernelSchemaRef};
use deltalake_kernel_executor::query::scan::expr_adapter::DeltaPhysicalExprAdapterFactory;
use prost::Message;
use serde::{Deserialize, Serialize};

use super::{
    PHYSICAL_POSITION_COLUMN, PublicFileIdMap,
    exec::{DeletionVectorEntry, DeltaScanExec, DvExecutionState},
    exec_meta::DeltaScanMetaExec,
    narrow::with_table_schema,
    physical_position_field,
    plan::{KernelScanPlan, ProjectedScanContract},
    runtime_filter::RuntimeScanFilePruner,
};
use crate::kernel::Snapshot;

fn invalid(error: impl std::fmt::Display) -> DataFusionError {
    DataFusionError::Plan(format!("Delta scan transport: {error}"))
}

/// The files are already chosen, so the kernel predicate that skips files stays here.
#[derive(Serialize, Deserialize)]
struct ScanPlan {
    snapshot: Snapshot,
    logical_schema: KernelSchemaRef,
    physical_schema: KernelSchemaRef,
    contract: ProjectedScanContract,
    parquet_read_schema: SchemaRef,
    parquet_predicate_schema: SchemaRef,
    parquet_predicate: Option<Vec<u8>>,
    evaluator_input_schema: KernelSchemaRef,
    evaluator_output_schema: KernelSchemaRef,
}

impl ScanPlan {
    fn capture(plan: &KernelScanPlan) -> Result<Self> {
        Ok(Self {
            snapshot: Snapshot::from_kernel_for_transport(plan.scan.snapshot().clone()),
            logical_schema: plan.scan.logical_schema().clone(),
            physical_schema: plan.scan.physical_schema().clone(),
            contract: plan.contract.clone(),
            parquet_read_schema: plan.parquet_read_schema.clone(),
            parquet_predicate_schema: plan.parquet_predicate_schema.clone(),
            parquet_predicate: plan
                .parquet_predicate
                .as_ref()
                .map(|expr| expr.to_bytes().map(|bytes| bytes.to_vec()))
                .transpose()?,
            evaluator_input_schema: plan.evaluator_input_schema.clone(),
            evaluator_output_schema: plan.evaluator_output_schema.clone(),
        })
    }

    fn restore(self, ctx: &TaskContext) -> Result<Arc<KernelScanPlan>> {
        let scan = self
            .snapshot
            .scan_builder()
            .with_schema(self.logical_schema)
            .build()
            .map_err(invalid)?;
        if scan.physical_schema() != &self.physical_schema {
            return Err(invalid("physical schema changed during reconstruction"));
        }
        Ok(Arc::new(KernelScanPlan {
            scan: Arc::new(scan),
            snapshot: self.snapshot,
            contract: self.contract,
            parquet_read_schema: self.parquet_read_schema,
            parquet_predicate_schema: self.parquet_predicate_schema,
            parquet_predicate: self
                .parquet_predicate
                .map(|bytes| Expr::from_bytes_with_ctx(&bytes, ctx))
                .transpose()?,
            evaluator_input_schema: self.evaluator_input_schema,
            evaluator_output_schema: self.evaluator_output_schema,
        }))
    }
}

/// A keep mask as the lengths of its runs, starting with a run of kept rows. A deletion vector
/// drops few rows, so this is far shorter than one value per row of the file.
#[derive(Serialize, Deserialize)]
pub(crate) struct KeepRuns(Vec<usize>);

impl From<&[bool]> for KeepRuns {
    fn from(mut mask: &[bool]) -> Self {
        let mut runs = Vec::new();
        let mut keep = true;
        while !mask.is_empty() {
            let run = mask.iter().take_while(|value| **value == keep).count();
            runs.push(run);
            mask = &mask[run..];
            keep = !keep;
        }
        Self(runs)
    }
}

impl From<KeepRuns> for Vec<bool> {
    fn from(KeepRuns(runs): KeepRuns) -> Self {
        let mut mask = Vec::with_capacity(runs.iter().sum());
        let mut keep = true;
        for run in runs {
            mask.resize(mask.len() + run, keep);
            keep = !keep;
        }
        mask
    }
}

/// What a scan that reads physical row positions knows of one file.
#[derive(Serialize, Deserialize)]
pub(crate) struct FilePositions {
    kept: Option<KeepRuns>,
    row_count: Option<u64>,
}

impl From<&DeletionVectorEntry> for FilePositions {
    fn from(entry: &DeletionVectorEntry) -> Self {
        Self {
            kept: entry.keep_mask.as_deref().map(KeepRuns::from),
            row_count: entry.row_count,
        }
    }
}

impl From<FilePositions> for DeletionVectorEntry {
    fn from(file: FilePositions) -> Self {
        Self {
            keep_mask: file.kept.map(Vec::from),
            row_count: file.row_count,
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) struct FileState {
    plan: ScanPlan,
    /// Each transform with the IDs of its files.
    transforms: Vec<(ExpressionRef, Vec<String>)>,
    public_file_ids: WireMap<String, String>,
}

impl FileState {
    /// The state of the files with the IDs `read`, or of all files.
    fn capture(
        plan: &KernelScanPlan,
        transforms: &HashMap<String, ExpressionRef>,
        ids: &PublicFileIdMap,
        read: Option<&HashSet<&str>>,
    ) -> Result<Self> {
        Ok(Self {
            plan: ScanPlan::capture(plan)?,
            transforms: by_transform(of_files(transforms, read))?,
            public_file_ids: of_files(ids, read)
                .into_iter()
                .map(|(id, public)| (id.clone(), public.clone()))
                .collect(),
        })
    }

    /// The transform of each file.
    fn transforms(transforms: Vec<(ExpressionRef, Vec<String>)>) -> HashMap<String, ExpressionRef> {
        transforms
            .into_iter()
            .flat_map(|(transform, files)| files.into_iter().map(move |id| (id, transform.clone())))
            .collect()
    }
}

/// The entries of `files` for the files with the IDs `read`, or all entries.
fn of_files<'a, T>(
    files: &'a HashMap<String, T>,
    read: Option<&HashSet<&str>>,
) -> Vec<(&'a String, &'a T)> {
    match read {
        Some(read) => read
            .iter()
            .filter_map(|id| files.get_key_value(*id))
            .collect(),
        None => files.iter().collect(),
    }
}

/// Each transform once. The files of a partition have equal ones, and a transform takes more space
/// than everything else that a plan holds of a file.
fn by_transform(
    files: Vec<(&String, &ExpressionRef)>,
) -> Result<Vec<(ExpressionRef, Vec<String>)>> {
    let mut transforms: WireMap<String, (ExpressionRef, Vec<String>)> = WireMap::new();
    for (id, transform) in files {
        let text = serde_json::to_string(transform).map_err(invalid)?;
        let (_, files) = transforms
            .entry(text)
            .or_insert_with(|| (transform.clone(), Vec::new()));
        files.push(id.clone());
    }
    Ok(transforms.into_values().collect())
}

#[derive(Serialize, Deserialize)]
pub(crate) enum ScanTransport {
    Data {
        files: FileState,
        /// Set for scans that read physical row positions.
        positions: Option<WireMap<String, FilePositions>>,
        statistics: WireMap<String, Vec<u8>>,
    },
    Metadata {
        files: FileState,
        selection_vectors: WireMap<String, KeepRuns>,
        input: Vec<VecDeque<(String, usize)>>,
        file_id_field: Option<FieldRef>,
        fetch: Option<usize>,
    },
}

impl ScanTransport {
    pub(crate) fn capture(plan: &dyn ExecutionPlan) -> Result<Option<Self>> {
        if let Some(scan) = plan.downcast_ref::<DeltaScanExec>() {
            Self::of_data(scan).map(Some)
        } else if let Some(scan) = plan.downcast_ref::<DeltaScanMetaExec>() {
            Self::of_metadata(scan).map(Some)
        } else {
            Ok(None)
        }
    }

    /// The scan with the state of the files that its input reads. A task of an engine that splits
    /// plans reads only a part of the files.
    pub(crate) fn of_data(scan: &DeltaScanExec) -> Result<Self> {
        Ok(Self::Data {
            files: FileState::capture(
                &scan.scan_plan,
                &scan.transforms,
                &scan.public_file_ids,
                scan.input_file_ids().as_ref(),
            )?,
            // One task reads all files of a scan with positions.
            positions: scan.dv_state.entries().map(|entries| {
                entries
                    .iter()
                    .map(|(id, entry)| (id.clone(), FilePositions::from(entry)))
                    .collect()
            }),
            statistics: scan
                .partition_stats
                .iter()
                .map(|(name, stats)| (name.clone(), ColumnStats::from(stats).encode_to_vec()))
                .collect(),
        })
    }

    fn of_metadata(scan: &DeltaScanMetaExec) -> Result<Self> {
        Ok(Self::Metadata {
            files: FileState::capture(
                &scan.scan_plan,
                &scan.transforms,
                &scan.public_file_ids,
                None,
            )?,
            selection_vectors: scan
                .selection_vectors
                .iter()
                .map(|mask| (mask.key().clone(), KeepRuns::from(mask.value().as_slice())))
                .collect(),
            input: scan.input.clone(),
            file_id_field: scan.file_id_field.clone(),
            fetch: scan.fetch,
        })
    }

    pub(crate) fn restore(
        self,
        inputs: &[Arc<dyn ExecutionPlan>],
        ctx: &TaskContext,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        match self {
            Self::Data {
                files,
                positions,
                statistics,
            } => {
                let [input] = inputs else {
                    return Err(invalid("data scan requires one child"));
                };
                let input = native_input(Arc::clone(input))?;
                let dv_state = match positions {
                    Some(entries) => DvExecutionState::of_decoded_input(
                        entries
                            .into_iter()
                            .map(|(id, file)| (id, file.into()))
                            .collect(),
                        &input,
                    )?,
                    None => DvExecutionState::NotPresent,
                };
                let statistics = statistics
                    .into_iter()
                    .map(|(name, bytes)| {
                        let stats = ColumnStats::decode(bytes.as_slice()).map_err(invalid)?;
                        Ok((name, ColumnStatistics::from(&stats)))
                    })
                    .collect::<Result<_>>()?;
                let scan = DeltaScanExec::new(
                    files.plan.restore(ctx)?,
                    input,
                    Arc::new(FileState::transforms(files.transforms)),
                    dv_state,
                    Arc::new(files.public_file_ids.into_iter().collect()),
                    statistics,
                    ExecutionPlanMetricsSet::new(),
                );
                scan.validate_input()?;
                Ok(Arc::new(scan))
            }
            Self::Metadata {
                files,
                selection_vectors,
                input,
                file_id_field,
                fetch,
            } => {
                if !inputs.is_empty() {
                    return Err(invalid("metadata scan has no children"));
                }
                let selection_vectors: DashMap<_, _> = selection_vectors
                    .into_iter()
                    .map(|(id, kept)| (id, kept.into()))
                    .collect();
                DeltaScanMetaExec::new(
                    files.plan.restore(ctx)?,
                    input,
                    Arc::new(FileState::transforms(files.transforms)),
                    Arc::new(selection_vectors),
                    Arc::new(files.public_file_ids.into_iter().collect()),
                    file_id_field,
                    ExecutionPlanMetricsSet::new(),
                )
                .with_fetch(fetch)
                .ok_or_else(|| invalid("metadata scan refused its row limit"))
            }
        }
    }
}

/// The child of a scan in a form that DataFusion's Parquet encoder carries completely:
///
/// - The expression adapter is left out. Every Delta scan uses the same one.
/// - The row position column is the last partition column. DataFusion puts virtual columns
///   after the partition columns, so no column changes its position.
/// - The predicate of the runtime file pruner is left out. It waits for values of this process.
pub(super) fn portable_input(
    input: Arc<dyn ExecutionPlan>,
    pruner: Option<&RuntimeScanFilePruner>,
) -> Result<Arc<dyn ExecutionPlan>> {
    rebuild_parquet_scans(input, |config, parquet| {
        let config = FileScanConfigBuilder::from(config.clone()).with_expr_adapter(None);
        let schema = parquet.table_schema();
        if schema.virtual_columns().is_empty() && pruner.is_none() {
            return config;
        }
        let partition_columns: Vec<_> = schema
            .table_partition_cols()
            .iter()
            .chain(schema.virtual_columns())
            .cloned()
            .collect();
        let schema = TableSchema::builder(Arc::clone(schema.file_schema()))
            .with_table_partition_cols(partition_columns)
            .build();
        let predicate = parquet.filter().and_then(|predicate| {
            let pruner = pruner.and_then(|pruner| pruner.predicate().expression_id());
            conjunction_opt(
                split_conjunction(&predicate)
                    .into_iter()
                    .filter(|term| pruner.is_none() || term.expression_id() != pruner)
                    .cloned(),
            )
        });
        config.with_source(Arc::new(with_table_schema(parquet, schema, predicate)))
    })
}

/// The child of a scan from its [portable form](portable_input).
fn native_input(input: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    rebuild_parquet_scans(input, |config, parquet| {
        let config = FileScanConfigBuilder::from(config.clone())
            .with_expr_adapter(Some(Arc::new(DeltaPhysicalExprAdapterFactory)));
        let schema = parquet.table_schema();
        let (positions, partition_columns): (Vec<FieldRef>, Vec<FieldRef>) = schema
            .table_partition_cols()
            .iter()
            .cloned()
            .partition(|field| field.name() == PHYSICAL_POSITION_COLUMN);
        if positions.is_empty() {
            return config;
        }
        let schema = TableSchema::builder(Arc::clone(schema.file_schema()))
            .with_table_partition_cols(partition_columns)
            .with_virtual_columns(vec![physical_position_field()])
            .build();
        config.with_source(Arc::new(with_table_schema(
            parquet,
            schema,
            parquet.filter(),
        )))
    })
}

fn rebuild_parquet_scans(
    input: Arc<dyn ExecutionPlan>,
    rebuild: impl Fn(&FileScanConfig, &ParquetSource) -> FileScanConfigBuilder,
) -> Result<Arc<dyn ExecutionPlan>> {
    let rebuilt = input.transform_up(|node| {
        let Some((config, parquet)) = node
            .downcast_ref::<DataSourceExec>()
            .and_then(|exec| exec.downcast_to_file_source::<ParquetSource>())
        else {
            return Ok(Transformed::no(node));
        };
        let config = rebuild(config, parquet).build();
        Ok(Transformed::yes(
            DataSourceExec::from_data_source(config) as Arc<dyn ExecutionPlan>
        ))
    })?;
    Ok(rebuilt.data)
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
    use datafusion::common::tree_node::TreeNodeRecursion;
    use datafusion::common::{ScalarValue, assert_batches_eq, assert_batches_sorted_eq};
    use datafusion::physical_plan::{
        ChildrenPropertiesMode, ReplaceChildrenOptions, collect, displayable, empty::EmptyExec,
        placeholder_row::PlaceholderRowExec, union::UnionExec,
    };
    use datafusion::prelude::{SessionContext, col, lit};
    use datafusion_datasource::{
        FileRange, PartitionedFile, file_groups::FileGroup, memory::MemorySourceConfig,
    };
    use rstest::rstest;
    use tempfile::TempDir;
    use url::Url;

    use crate::DeltaTable;
    use crate::delta_datafusion::{RuntimeFileFilter, TableProviderBuilder};
    use crate::kernel::DataType;
    use crate::test_utils::other_process::transported;

    #[test]
    fn a_keep_mask_is_the_lengths_of_its_runs() {
        let (kept, dropped) = (true, false);
        for (mask, expected) in [
            (vec![], vec![]),
            (vec![kept], vec![1]),
            (vec![dropped], vec![0, 1]),
            (vec![dropped, dropped, kept], vec![0, 2, 1]),
            (vec![kept, kept, kept, dropped, kept], vec![3, 1, 1]),
        ] {
            let runs = KeepRuns::from(mask.as_slice());
            assert_eq!(runs.0, expected);
            assert_eq!(Vec::from(runs), mask);
        }
        let mut mask = vec![kept; 1_000_000];
        mask[999_998] = dropped;
        let runs = KeepRuns::from(mask.as_slice());
        assert_eq!(serde_json::to_string(&runs).unwrap(), "[999998,1,1]");
    }

    async fn fixture(name: &str) -> DeltaTable {
        let path = std::path::Path::new("../test/tests/data").join(name);
        let url = Url::from_directory_path(path.canonicalize().unwrap()).unwrap();
        crate::open_table(url).await.unwrap()
    }

    /// A table with two files in each of the partitions `a` and `b`:
    /// `n` is 1 and 2, 3 and 4 in `a`, 5 and 6, 7 and 8 in `b`.
    async fn numbers() -> (TempDir, DeltaTable) {
        let directory = tempfile::tempdir().unwrap();
        let url = Url::from_directory_path(directory.path().canonicalize().unwrap()).unwrap();
        let mut table = DeltaTable::try_from_url(url)
            .await
            .unwrap()
            .create()
            .with_column("n", DataType::LONG, true, None)
            .with_column("letter", DataType::STRING, true, None)
            .with_partition_columns(["letter"])
            .await
            .unwrap();
        for first in [1, 3] {
            let numbers = [first, first + 1, first + 4, first + 5];
            let rows = RecordBatch::try_from_iter_with_nullable([
                (
                    "n",
                    Arc::new(Int64Array::from(numbers.to_vec())) as ArrayRef,
                    true,
                ),
                (
                    "letter",
                    Arc::new(StringArray::from(vec!["a", "a", "b", "b"])),
                    true,
                ),
            ]);
            table = table.write([rows.unwrap()]).await.unwrap();
        }
        (directory, table)
    }

    /// The plan of `sql` over the relation `t`, which `provider` builds.
    async fn plan(provider: TableProviderBuilder, sql: &str) -> Arc<dyn ExecutionPlan> {
        let context = SessionContext::new();
        context
            .register_table("t", provider.await.unwrap())
            .unwrap();
        let frame = context.sql(sql).await.unwrap();
        frame.create_physical_plan().await.unwrap()
    }

    fn text(plan: &Arc<dyn ExecutionPlan>) -> String {
        displayable(plan.as_ref()).indent(true).to_string()
    }

    /// The plan of another process, which also encodes what it got. Both show the same plan.
    fn received(plan: &Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        let context = SessionContext::new();
        let received = transported(Arc::clone(plan), &context).unwrap();
        assert_eq!(text(&received), text(plan));
        let received = transported(received, &context).unwrap();
        assert_eq!(text(&received), text(plan));
        received
    }

    async fn run(plan: Arc<dyn ExecutionPlan>) -> Vec<RecordBatch> {
        collect(plan, SessionContext::new().task_ctx())
            .await
            .unwrap()
    }

    fn with_child(
        scan: DeltaScanExec,
        child: Arc<dyn ExecutionPlan>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let options = ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
        Arc::new(scan).replace_children(vec![child], options)
    }

    fn scans<T: ExecutionPlan + Clone>(plan: &Arc<dyn ExecutionPlan>) -> Vec<T> {
        let mut scans = Vec::new();
        plan.apply(|node| {
            scans.extend(node.downcast_ref::<T>().cloned());
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        scans
    }

    /// The filters of the Parquet scans in `plan`.
    fn parquet_filters(plan: &Arc<dyn ExecutionPlan>) -> Vec<Option<String>> {
        let mut filters = Vec::new();
        plan.apply(|node| {
            let scan = node.downcast_ref::<DataSourceExec>();
            let scan = scan.and_then(|scan| scan.downcast_to_file_source::<ParquetSource>());
            filters
                .extend(scan.map(|(_, parquet)| parquet.filter().map(|filter| filter.to_string())));
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        filters
    }

    #[tokio::test]
    async fn another_process_applies_the_deletion_vectors() {
        // The values are 0 to 9. The deletion vector removes 0 and 9.
        let table = fixture("table-with-dv-small").await;
        let provider = table.table_provider().with_row_offset_column("offset");
        let plan = plan(provider, "SELECT value, \"offset\" FROM t WHERE value <> 4").await;
        assert_eq!(scans::<DeltaScanExec>(&plan).len(), 1);

        let received = received(&plan);

        for plan in [plan, received] {
            assert_batches_sorted_eq!(
                [
                    "+-------+--------+",
                    "| value | offset |",
                    "+-------+--------+",
                    "| 1     | 1      |",
                    "| 2     | 2      |",
                    "| 3     | 3      |",
                    "| 5     | 5      |",
                    "| 6     | 6      |",
                    "| 7     | 7      |",
                    "| 8     | 8      |",
                    "+-------+--------+",
                ],
                &run(plan).await
            );
        }
    }

    #[tokio::test]
    async fn another_process_reads_the_positions_of_rows_without_deletion_vectors() {
        let (_directory, table) = numbers().await;
        let provider = table.table_provider().with_row_offset_column("offset");
        let plan = plan(provider, "SELECT n, letter, \"offset\" FROM t WHERE n > 2").await;

        let received = received(&plan);

        for plan in [plan, received] {
            assert_batches_sorted_eq!(
                [
                    "+---+--------+--------+",
                    "| n | letter | offset |",
                    "+---+--------+--------+",
                    "| 3 | a      | 0      |",
                    "| 4 | a      | 1      |",
                    "| 5 | b      | 0      |",
                    "| 6 | b      | 1      |",
                    "| 7 | b      | 0      |",
                    "| 8 | b      | 1      |",
                    "+---+--------+--------+",
                ],
                &run(plan).await
            );
        }
    }

    #[tokio::test]
    async fn another_process_reads_no_row_of_a_scan_without_files() {
        let (_directory, table) = numbers().await;
        let provider = table.table_provider().with_row_offset_column("offset");
        let plan = plan(provider, "SELECT n, \"offset\" FROM t WHERE n > 8").await;
        let scan = scans::<DeltaScanExec>(&plan).remove(0);
        let child = Arc::clone(scan.children()[0]);
        assert!(child.is::<EmptyExec>());

        let received = received(&plan);

        for plan in [plan, received] {
            assert!(run(plan).await.is_empty());
        }
        // An optimizer rule can build the scan again with the child that it has.
        assert!(with_child(scan, child).is_ok());
    }

    /// `scan` over the files of its input that `kept` accepts, by their place.
    fn part_of(scan: &DeltaScanExec, kept: impl Fn(usize) -> bool) -> Arc<dyn ExecutionPlan> {
        rebuild_parquet_scans(Arc::clone(scan.children()[0]), |config, _| {
            let files = config.file_groups.iter().flat_map(|group| group.iter());
            let files = files.enumerate().filter(|(place, _)| kept(*place));
            let files = files.map(|(_, file)| file.clone()).collect();
            FileScanConfigBuilder::from(config.clone())
                .with_file_groups(vec![FileGroup::new(files)])
        })
        .unwrap()
    }

    /// The scan file IDs that travel with `scan`, which has a file column, sorted.
    fn carried(scan: &DeltaScanExec) -> Vec<String> {
        let Some(ScanTransport::Data { files, .. }) = ScanTransport::capture(scan).unwrap() else {
            panic!("a data scan");
        };
        let sorted = |mut ids: Vec<String>| {
            ids.sort();
            ids
        };
        let transforms = files.transforms.into_iter().flat_map(|(_, files)| files);
        let transforms = sorted(transforms.collect());
        assert_eq!(
            transforms,
            sorted(files.public_file_ids.into_keys().collect())
        );
        transforms
    }

    fn with_input(scan: &DeltaScanExec, input: Arc<dyn ExecutionPlan>) -> DeltaScanExec {
        let scan = with_child(scan.clone(), input).unwrap();
        scan.downcast_ref::<DeltaScanExec>().unwrap().clone()
    }

    #[tokio::test]
    async fn a_task_carries_the_state_of_the_files_that_it_reads() {
        let (_directory, table) = numbers().await;
        let provider = table.table_provider().with_file_column("file");
        let plan = plan(provider, "SELECT n, letter, file FROM t").await;
        let scan = scans::<DeltaScanExec>(&plan).remove(0);
        let all = carried(&scan);
        assert_eq!(all.len(), 4);

        let mut rows = Vec::new();
        for place in 0..4 {
            let task = with_input(&scan, part_of(&scan, |file| file == place));
            assert_eq!(carried(&task), all[place..=place]);
            let task: Arc<dyn ExecutionPlan> = Arc::new(task);
            let read = run(received(&task)).await;
            assert_eq!(read, run(task).await);
            rows.extend(read);
        }
        let schema = rows[0].schema();
        let rows = arrow::compute::concat_batches(&schema, &rows).unwrap();
        let expected = arrow::compute::concat_batches(&schema, &run(plan).await).unwrap();
        let sorted = |rows: &RecordBatch| {
            let order = arrow::compute::sort_to_indices(rows.column(0), None, None).unwrap();
            arrow::compute::take_record_batch(rows, &order).unwrap()
        };
        assert_eq!(rows.num_rows(), 8);
        assert_eq!(sorted(&rows), sorted(&expected));
    }

    #[tokio::test]
    async fn the_files_of_a_partition_share_their_transform() {
        let (_directory, table) = numbers().await;
        for (sql, expected) in [
            ("SELECT n, letter FROM t", vec![2, 2]),
            ("SELECT n, letter FROM t WHERE letter = 'b'", vec![2]),
        ] {
            let plan = plan(table.table_provider(), sql).await;
            let scan = scans::<DeltaScanExec>(&plan).remove(0);
            let Some(ScanTransport::Data { files, .. }) = ScanTransport::capture(&scan).unwrap()
            else {
                panic!("a data scan");
            };
            let shared: Vec<_> = files.transforms.iter().map(|(_, ids)| ids.len()).collect();
            assert_eq!(shared, expected, "{sql}");
            assert_eq!(FileState::transforms(files.transforms), *scan.transforms);
        }
    }

    #[tokio::test]
    async fn a_scan_with_another_input_than_files_carries_all_files() {
        let (_directory, table) = numbers().await;
        let provider = table.table_provider().with_file_column("file");
        let plan = plan(provider, "SELECT n, letter, file FROM t").await;
        let scan = scans::<DeltaScanExec>(&plan).remove(0);
        let all = carried(&scan);
        let schema = scan.children()[0].schema();
        let union = |inputs| UnionExec::try_new(inputs).unwrap();
        let first = || part_of(&scan, |file| file == 0);
        let last = || part_of(&scan, |file| file == 3);

        let files = with_input(&scan, union(vec![first(), last()]));
        assert_eq!(carried(&files), [all[0].clone(), all[3].clone()]);
        let nothing: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&schema)));
        let files = with_input(&scan, union(vec![last(), Arc::clone(&nothing)]));
        assert_eq!(carried(&files), all[3..]);
        assert!(carried(&with_input(&scan, nothing)).is_empty());

        let memory = MemorySourceConfig::try_new_exec(&[vec![]], Arc::clone(&schema), None);
        let files = with_input(&scan, union(vec![first(), memory.unwrap()]));
        assert_eq!(carried(&files), all);
        let files = with_input(&scan, Arc::new(PlaceholderRowExec::new(schema)));
        assert_eq!(carried(&files), all);
        let unnamed = rebuild_parquet_scans(first(), |config, _| {
            let mut files = config.file_groups[0].files().to_vec();
            files[0].partition_values[0] = ScalarValue::Utf8(None);
            FileScanConfigBuilder::from(config.clone())
                .with_file_groups(vec![FileGroup::new(files)])
        });
        assert_eq!(carried(&with_input(&scan, unnamed.unwrap())), all);
    }

    #[rstest]
    #[case::partitions(
        "delta-0.8.0-partitioned",
        "SELECT value, year, day FROM t WHERE year = '2021' ORDER BY value"
    )]
    #[case::mapped_columns(
        "table_with_column_mapping",
        "SELECT \"Super Name\" FROM t WHERE \"Company Very Short\" = 'BMS' ORDER BY 1"
    )]
    #[case::deletion_vectors(
        "table_with_deletion_logs",
        "SELECT id, name FROM t WHERE id > 1 ORDER BY id"
    )]
    #[tokio::test]
    async fn another_process_reads_the_same_rows(#[case] name: &str, #[case] sql: &str) {
        let plan = plan(fixture(name).await.table_provider(), sql).await;
        let received = received(&plan);
        let expected = run(plan).await;
        assert!(!expected.is_empty());
        assert_eq!(run(received).await, expected);
    }

    #[rstest]
    #[case::equal("x = CAST('NaN' AS DOUBLE)")]
    #[case::not_equal("x <> CAST('NaN' AS DOUBLE)")]
    #[case::less("x < CAST('inf' AS DOUBLE)")]
    #[case::greater("x > CAST('-inf' AS DOUBLE)")]
    #[tokio::test]
    async fn another_process_compares_with_nan_and_infinity(#[case] condition: &str) {
        let directory = tempfile::tempdir().unwrap();
        let url = Url::from_directory_path(directory.path().canonicalize().unwrap()).unwrap();
        let values = [1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        let column: ArrayRef = Arc::new(Float64Array::from(values.to_vec()));
        let rows = RecordBatch::try_from_iter([("x", column)]).unwrap();
        let table = DeltaTable::try_from_url(url).await.unwrap();
        let table = table.write([rows]).await.unwrap();

        let sql = format!("SELECT x FROM t WHERE {condition}");
        let plan = plan(table.table_provider(), &sql).await;
        let received = received(&plan);
        assert_eq!(run(received).await, run(plan).await);
    }

    #[tokio::test]
    async fn another_process_knows_the_statistics_of_partition_columns() {
        let (_directory, table) = numbers().await;
        let plan = plan(table.table_provider(), "SELECT * FROM t").await;

        let expected = &scans::<DeltaScanExec>(&plan)[0].partition_stats;
        let received = &scans::<DeltaScanExec>(&received(&plan))[0].partition_stats;

        assert!(expected.contains_key("letter"));
        assert_eq!(received, expected);
    }

    /// The runtime filter waits for values of its own process. Another process reads all files
    /// that the planner chose, and applies every other filter.
    #[tokio::test]
    async fn another_process_does_not_wait_for_a_runtime_filter() {
        let (_directory, table) = numbers().await;
        let filter = RuntimeFileFilter::default();
        filter.set(vec![col("letter").eq(lit("a"))]).unwrap();
        let provider = table
            .table_provider()
            .with_runtime_file_filter(Arc::clone(&filter));
        let plan = plan(provider, "SELECT n FROM t WHERE n <> 6").await;
        let local_filter = parquet_filters(&plan).remove(0).unwrap();
        assert_eq!(
            local_filter,
            "n@0 != 6 AND DynamicFilter [ empty ] AND n@0 != 6"
        );

        let received = transported(Arc::clone(&plan), &SessionContext::new()).unwrap();

        assert_eq!(
            parquet_filters(&received),
            [Some("n@0 != 6 AND n@0 != 6".to_string())]
        );
        assert_batches_sorted_eq!(
            [
                "+---+", "| n |", "+---+", "| 1 |", "| 2 |", "| 3 |", "| 4 |", "+---+"
            ],
            &run(plan).await
        );
        assert_batches_sorted_eq!(
            [
                "+---+", "| n |", "+---+", "| 1 |", "| 2 |", "| 3 |", "| 4 |", "| 5 |", "| 7 |",
                "| 8 |", "+---+"
            ],
            &run(received).await
        );
    }

    #[tokio::test]
    async fn another_process_answers_from_the_metadata() {
        let (_directory, table) = numbers().await;
        let provider = table.table_provider().with_file_column("file");
        let sql = "SELECT letter, file FROM t ORDER BY letter, file LIMIT 3";
        let by_file = plan(provider, sql).await;
        let some = plan(table.table_provider(), "SELECT letter FROM t LIMIT 3").await;
        let all = plan(
            fixture("table-with-dv-small").await.table_provider(),
            "SELECT COUNT(*) AS n FROM t",
        )
        .await;

        for (plan, fetch) in [(&by_file, None), (&some, Some(3))] {
            let scans = scans::<DeltaScanMetaExec>(plan);
            assert_eq!(scans.len(), 1, "{}", text(plan));
            assert_eq!(scans[0].fetch, fetch);
        }
        // A sorted scan with a limit keeps its threshold after a run, and sends it with the plan.
        let received_by_file = received(&by_file);
        let expected = run(by_file).await;
        assert_eq!(expected[0].num_rows(), 3);
        assert_eq!(run(received_by_file).await, expected);
        let letters: usize = run(received(&some))
            .await
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(letters, 3);
        assert_batches_eq!(
            ["+---+", "| n |", "+---+", "| 8 |", "+---+"],
            &run(received(&all)).await
        );
    }

    fn refusal(transport: ScanTransport, inputs: &[Arc<dyn ExecutionPlan>]) -> String {
        let error = transport.restore(inputs, &SessionContext::new().task_ctx());
        error.unwrap_err().strip_backtrace()
    }

    #[tokio::test]
    async fn a_payload_with_other_children_is_refused() {
        let table = fixture("table-with-dv-small").await;
        let data = plan(table.table_provider(), "SELECT value FROM t").await;
        let data = scans::<DeltaScanExec>(&data).remove(0);
        let (_directory, table) = numbers().await;
        let metadata = plan(table.table_provider(), "SELECT letter FROM t").await;
        let metadata = scans::<DeltaScanMetaExec>(&metadata).remove(0);
        let input = data.portable_input().unwrap();

        let of = |scan: &dyn ExecutionPlan| ScanTransport::capture(scan).unwrap().unwrap();
        for inputs in [vec![], vec![Arc::clone(&input); 2]] {
            assert_eq!(
                refusal(of(&data), &inputs),
                "Error during planning: Delta scan transport: data scan requires one child"
            );
        }
        assert_eq!(
            refusal(of(&metadata), &[Arc::clone(&input)]),
            "Error during planning: Delta scan transport: metadata scan has no children"
        );
        // A limit below a deletion vector would count deleted rows.
        let limited = input.with_fetch(Some(1)).unwrap();
        assert_eq!(
            refusal(of(&data), &[limited]),
            "Error during planning: DV child has fetch limit 1"
        );
        assert!(ScanTransport::capture(input.as_ref()).unwrap().is_none());
    }

    #[tokio::test]
    async fn the_files_of_a_child_must_be_those_of_the_deletion_vectors() {
        let table = fixture("table-with-dv-small").await;
        let plan = plan(table.table_provider(), "SELECT value FROM t").await;
        let scan = scans::<DeltaScanExec>(&plan).remove(0);

        type Change = fn(&mut Vec<PartitionedFile>);
        let changes: [(Change, &str); 5] = [
            (Vec::clear, "DV child omits selected files"),
            (
                |files| files[0].partition_values.clear(),
                "DV child file has no scan file ID",
            ),
            (
                |files| files[0].partition_values[0] = ScalarValue::Utf8(None),
                "DV child file has no scan file ID",
            ),
            (
                |files| files[0].partition_values[0] = ScalarValue::LargeUtf8(Some("7".into())),
                "DV child has unknown file ID '7'",
            ),
            (
                |files| files[0].range = Some(FileRange { start: 0, end: 9 }),
                "DV child file '0' uses a byte range",
            ),
        ];
        for (change, reason) in changes {
            let child = rebuild_parquet_scans(scan.portable_input().unwrap(), |config, _| {
                let groups = config.file_groups.iter().map(|group| {
                    let mut files = group.files().to_vec();
                    change(&mut files);
                    FileGroup::new(files)
                });
                FileScanConfigBuilder::from(config.clone()).with_file_groups(groups.collect())
            });
            assert_eq!(
                refusal(ScanTransport::of_data(&scan).unwrap(), &[child.unwrap()]),
                format!("Error during planning: {reason}")
            );
        }

        let empty: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(scan.children()[0].schema()));
        let reason = "Error during planning: DV child omits selected files";
        assert_eq!(
            refusal(
                ScanTransport::of_data(&scan).unwrap(),
                &[Arc::clone(&empty)]
            ),
            reason
        );
        assert_eq!(
            with_child(scan, empty).unwrap_err().strip_backtrace(),
            reason
        );
    }

    #[tokio::test]
    async fn a_scan_whose_schema_cannot_be_planned_again_is_refused() {
        let (_directory, table) = numbers().await;
        let plan = plan(table.table_provider(), "SELECT n, letter FROM t").await;
        let scan = scans::<DeltaScanExec>(&plan).remove(0);
        let mut transport = ScanTransport::of_data(&scan).unwrap();
        let ScanTransport::Data { files, .. } = &mut transport else {
            panic!("the plan has a data scan");
        };
        // The physical schema has no partition column.
        files.plan.physical_schema = Arc::clone(&files.plan.logical_schema);

        assert_eq!(
            refusal(transport, &[scan.portable_input().unwrap()]),
            "Error during planning: Delta scan transport: physical schema changed during \
             reconstruction"
        );
    }
}
