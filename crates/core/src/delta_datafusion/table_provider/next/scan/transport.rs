//! Transport the native, already planned scan. No file discovery or snapshot
//! advancement occurs while decoding; the child retains its exact file groups.
//!
//! DataFusion's Parquet encoder does not know everything that a Delta scan sets on its child:
//! it refuses the Delta expression adapter and leaves virtual columns out. [`DeltaScanExec`]
//! therefore encodes its child itself, in the form of [`portable_input`], and
//! [`ScanTransport::restore`] sets these parts again.
use std::{
    collections::{HashMap as WireMap, VecDeque},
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
use delta_kernel::{ExpressionRef, PredicateRef, schema::SchemaRef as KernelSchemaRef};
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

#[derive(Serialize, Deserialize)]
struct ScanPlan {
    snapshot: Snapshot,
    logical_schema: KernelSchemaRef,
    physical_schema: KernelSchemaRef,
    predicate: Option<PredicateRef>,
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
            predicate: plan.scan_predicate.clone(),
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
            .with_predicate(self.predicate.clone())
            .build()
            .map_err(invalid)?;
        if scan.physical_schema() != &self.physical_schema {
            return Err(invalid("physical schema changed during reconstruction"));
        }
        Ok(Arc::new(KernelScanPlan {
            scan: Arc::new(scan),
            snapshot: self.snapshot,
            scan_predicate: self.predicate,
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
struct KeepRuns(Vec<usize>);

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
struct FilePositions {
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
    transforms: WireMap<String, ExpressionRef>,
    public_file_ids: WireMap<String, String>,
}

impl FileState {
    fn capture(
        plan: &KernelScanPlan,
        transforms: &HashMap<String, ExpressionRef>,
        ids: &PublicFileIdMap,
    ) -> Result<Self> {
        Ok(Self {
            plan: ScanPlan::capture(plan)?,
            transforms: transforms
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            public_file_ids: ids.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        })
    }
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

    pub(crate) fn of_data(scan: &DeltaScanExec) -> Result<Self> {
        Ok(Self::Data {
            files: FileState::capture(&scan.scan_plan, &scan.transforms, &scan.public_file_ids)?,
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
            files: FileState::capture(&scan.scan_plan, &scan.transforms, &scan.public_file_ids)?,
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
                    Arc::new(files.transforms.into_iter().collect()),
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
                    Arc::new(files.transforms.into_iter().collect()),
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
