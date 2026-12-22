//! The file scans of a change feed, in a form that another process can run.
//!
//! DataFusion's file protobuf leaves out `PartitionedFile::extensions`, where a change feed keeps
//! the rows to read of each file, for example those that a deletion vector removed.
//! [`CdfScanExec`] carries them, and the DataFusion scan inside it does all the reading.
use std::sync::Arc;

use datafusion::{
    common::{
        DataFusionError, Result, Statistics, config::ConfigOptions, tree_node::TreeNodeRecursion,
    },
    datasource::physical_plan::parquet::{ParquetAccessPlan, RowGroupAccess},
    execution::TaskContext,
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PhysicalExpr,
        PlanProperties, ReplaceChildrenOptions, SendableRecordBatchStream, metrics::MetricsSet,
        projection::ProjectionExec, statistics::StatisticsArgs,
    },
};
use datafusion_datasource::{
    PartitionedFile, file_scan_config::FileScanConfig, source::DataSourceExec,
};
use datafusion_proto::{
    physical_plan::{
        PhysicalExtensionCodec, PhysicalPlanDecodeContext, PhysicalPlanNodeExt,
        PhysicalProtoConverterExtension,
    },
    protobuf::PhysicalPlanNode,
};
use parquet::arrow::arrow_reader::{RowSelection, RowSelector};
use prost::Message;
use serde::{Deserialize, Serialize};

fn invalid(reason: impl std::fmt::Display) -> DataFusionError {
    DataFusionError::Plan(format!("Delta CDF transport: {reason}"))
}

/// A scan of the files of one kind of change.
///
/// It is a leaf for the optimizer, and offers what the scan inside it can take over.
#[derive(Debug)]
pub(crate) struct CdfScanExec {
    input: Arc<DataSourceExec>,
}

impl CdfScanExec {
    pub(crate) fn new(input: Arc<DataSourceExec>) -> Self {
        Self { input }
    }

    /// The scan of `input`, which DataFusion made from the input of another scan.
    fn of(input: &dyn ExecutionPlan) -> Result<Arc<dyn ExecutionPlan>> {
        let input = input
            .downcast_ref::<DataSourceExec>()
            .ok_or_else(|| invalid("a changed file scan is no data source"))?;
        Ok(Arc::new(Self::new(Arc::new(input.clone()))))
    }
}

impl DisplayAs for CdfScanExec {
    fn fmt_as(
        &self,
        format: DisplayFormatType,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        match format {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "{}: ", self.name())?;
            }
            DisplayFormatType::TreeRender => {}
        }
        self.input.data_source().fmt_as(format, f)
    }
}

impl ExecutionPlan for CdfScanExec {
    fn name(&self) -> &str {
        "DeltaCdfScanExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.is_empty() {
            Ok(self)
        } else {
            Err(invalid("a scan has no children"))
        }
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn reset_state(self: Arc<Self>) -> Result<Arc<dyn ExecutionPlan>> {
        let input = Arc::clone(&self.input).reset_state()?;
        Self::of(input.as_ref())
    }

    fn repartitioned(
        &self,
        target_partitions: usize,
        config: &ConfigOptions,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        self.input
            .repartitioned(target_partitions, config)?
            .map(|input| Self::of(input.as_ref()))
            .transpose()
    }

    fn try_swapping_with_projection(
        &self,
        projection: &ProjectionExec,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        self.input
            .try_swapping_with_projection(projection)?
            .map(|input| Self::of(input.as_ref()))
            .transpose()
    }

    fn fetch(&self) -> Option<usize> {
        self.input.fetch()
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        let input = self.input.with_fetch(limit)?;
        Self::of(input.as_ref()).ok()
    }

    fn apply_expressions(
        &self,
        visitor: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        self.input.apply_expressions(visitor)
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        self.input.statistics_from_inputs(input_stats, args)
    }

    fn metrics(&self) -> Option<MetricsSet> {
        self.input.metrics()
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.input.execute(partition, context)
    }
}

/// The rows to read from one row group, see [`RowGroupAccess`].
#[derive(Serialize, Deserialize)]
enum RowGroup {
    Skip,
    Scan,
    /// The length of each run of rows, and whether it is skipped.
    Selection(Vec<(usize, bool)>),
}

impl From<&RowGroupAccess> for RowGroup {
    fn from(access: &RowGroupAccess) -> Self {
        match access {
            RowGroupAccess::Skip => Self::Skip,
            RowGroupAccess::Scan => Self::Scan,
            RowGroupAccess::Selection(selection) => {
                let runs: Vec<RowSelector> = selection.clone().into();
                Self::Selection(runs.iter().map(|run| (run.row_count, run.skip)).collect())
            }
        }
    }
}

impl From<RowGroup> for RowGroupAccess {
    fn from(row_group: RowGroup) -> Self {
        match row_group {
            RowGroup::Skip => Self::Skip,
            RowGroup::Scan => Self::Scan,
            RowGroup::Selection(runs) => {
                let runs = runs
                    .into_iter()
                    .map(|(row_count, skip)| RowSelector { row_count, skip });
                Self::Selection(RowSelection::from(runs.collect::<Vec<_>>()))
            }
        }
    }
}

/// What DataFusion's protobuf leaves out of one file.
#[derive(Serialize, Deserialize)]
struct FileRows {
    path: String,
    /// The row groups, or `None` for a file that is read whole.
    row_groups: Option<Vec<RowGroup>>,
}

impl FileRows {
    fn of(file: &PartitionedFile) -> Result<Self> {
        let access = file.extensions.get::<ParquetAccessPlan>();
        if file.extensions.len() != usize::from(access.is_some()) {
            return Err(invalid("a file has an unknown extension"));
        }
        Ok(Self {
            path: file.object_meta.location.to_string(),
            row_groups: access.map(|access| access.inner().iter().map(RowGroup::from).collect()),
        })
    }

    fn restore(self, file: &mut PartitionedFile) -> Result<()> {
        if file.object_meta.location.as_ref() != self.path {
            return Err(invalid("a file has another path"));
        }
        if let Some(row_groups) = self.row_groups {
            let access = row_groups.into_iter().map(RowGroupAccess::from).collect();
            file.extensions.insert(ParquetAccessPlan::new(access));
        }
        Ok(())
    }
}

fn file_scan(input: &DataSourceExec) -> Result<&FileScanConfig> {
    input
        .data_source()
        .downcast_ref::<FileScanConfig>()
        .ok_or_else(|| invalid("the data source reads no files"))
}

#[derive(Serialize, Deserialize)]
pub(crate) struct CdfTransport {
    /// The files of `input` in the order of its groups.
    groups: Vec<Vec<FileRows>>,
    /// The file scan as DataFusion encodes it.
    input: Vec<u8>,
}

impl CdfTransport {
    pub(crate) fn capture(
        scan: &CdfScanExec,
        converter: &dyn PhysicalProtoConverterExtension,
        codec: &dyn PhysicalExtensionCodec,
    ) -> Result<Self> {
        let groups = file_scan(&scan.input)?
            .file_groups
            .iter()
            .map(|group| group.iter().map(FileRows::of).collect())
            .collect::<Result<_>>()?;
        let input = PhysicalPlanNode::try_from_physical_plan_with_converter(
            scan.input.clone(),
            codec,
            converter,
        )?;
        Ok(Self {
            groups,
            input: input.encode_to_vec(),
        })
    }

    pub(crate) fn restore(
        self,
        context: &TaskContext,
        converter: &dyn PhysicalProtoConverterExtension,
        codec: &dyn PhysicalExtensionCodec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let node = PhysicalPlanNode::decode(self.input.as_slice()).map_err(invalid)?;
        let input = converter
            .proto_to_execution_plan(&node, &PhysicalPlanDecodeContext::new(context, codec))?;
        let input = input
            .downcast_ref::<DataSourceExec>()
            .ok_or_else(|| invalid("the file scan is no data source"))?;
        let mut config = file_scan(input)?.clone();
        if config.file_groups.len() != self.groups.len() {
            return Err(invalid("the number of file groups has changed"));
        }
        for (group, rows) in config.file_groups.iter_mut().zip(self.groups) {
            if group.len() != rows.len() {
                return Err(invalid("the number of files in a group has changed"));
            }
            for (index, rows) in rows.into_iter().enumerate() {
                rows.restore(&mut group[index])?;
            }
        }
        Ok(Arc::new(CdfScanExec::new(Arc::new(
            input.clone().with_data_source(Arc::new(config)),
        ))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use datafusion::common::assert_batches_sorted_eq;
    use datafusion::common::tree_node::TreeNode as _;
    use datafusion::physical_plan::{
        ExecutionPlanProperties, collect, displayable, empty::EmptyExec,
        execution_plan::reset_plan_states, union::UnionExec,
    };
    use datafusion::prelude::{SessionConfig, SessionContext};
    use datafusion_datasource::{file_groups::FileGroup, memory::MemorySourceConfig};
    use datafusion_proto::physical_plan::{AsExecutionPlan as _, DefaultPhysicalProtoConverter};
    use rstest::rstest;
    use url::Url;

    use crate::delta_datafusion::cdf::scan::DeltaCdfTableProvider;
    use crate::delta_datafusion::physical_codec::DeltaExecutionCodec;
    use crate::kernel::Version;
    use crate::test_utils::other_process::transported;

    /// A table with 300 rows in three row groups. Deletion vectors removed the rows 5, 150 and
    /// 299 in version 2, and 99, 100 and 200 in version 3.
    const THREE_ROW_GROUPS: &str = "cdf-table-dv-multi-row-group";

    /// The plan of `sql` over the relation `changes`, the change feed of a fixture.
    async fn plan(fixture: &str, from: Version, sql: &str) -> Arc<dyn ExecutionPlan> {
        let path = std::path::Path::new("../test/tests/data").join(fixture);
        let url = Url::from_directory_path(path.canonicalize().unwrap()).unwrap();
        let table = crate::open_table(url).await.unwrap();
        let feed = table.scan_cdf().with_starting_version(from);
        let provider = DeltaCdfTableProvider::try_new(feed).unwrap();
        let context = SessionContext::new();
        context
            .register_table("changes", Arc::new(provider))
            .unwrap();
        let frame = context.sql(sql).await.unwrap();
        frame.create_physical_plan().await.unwrap()
    }

    fn text(plan: &Arc<dyn ExecutionPlan>) -> String {
        displayable(plan.as_ref()).indent(true).to_string()
    }

    /// The change-feed scans of `plan`, with its inputs.
    fn scans(plan: &Arc<dyn ExecutionPlan>) -> Vec<Arc<CdfScanExec>> {
        let mut scans = Vec::new();
        plan.apply(|node| {
            let scan = node.downcast_ref::<CdfScanExec>();
            scans.extend(scan.map(|scan| Arc::new(CdfScanExec::new(Arc::clone(&scan.input)))));
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        scans
    }

    async fn run(plan: Arc<dyn ExecutionPlan>) -> Vec<arrow_array::RecordBatch> {
        collect(plan, SessionContext::new().task_ctx())
            .await
            .unwrap()
    }

    /// The rows of `plan` as text, in order.
    async fn rows(plan: Arc<dyn ExecutionPlan>) -> Vec<String> {
        let table = arrow_cast::pretty::pretty_format_batches(&run(plan).await)
            .unwrap()
            .to_string();
        let mut rows: Vec<_> = table.lines().map(str::to_owned).collect();
        rows.sort_unstable();
        rows
    }

    #[tokio::test]
    async fn another_process_reads_the_rows_that_deletion_vectors_select() {
        let sql = "SELECT id, _change_type, _commit_version FROM changes";
        let local = plan(THREE_ROW_GROUPS, 2, sql).await;
        let context = SessionContext::new();

        let received = transported(Arc::clone(&local), &context).unwrap();
        // A scheduler encodes a decoded plan again.
        let received = transported(received, &context).unwrap();

        assert_eq!(text(&received), text(&local));
        for plan in [local, received] {
            assert_batches_sorted_eq!(
                [
                    "+-----+--------------+-----------------+",
                    "| id  | _change_type | _commit_version |",
                    "+-----+--------------+-----------------+",
                    "| 100 | delete       | 3               |",
                    "| 150 | delete       | 2               |",
                    "| 200 | delete       | 3               |",
                    "| 299 | delete       | 2               |",
                    "| 5   | delete       | 2               |",
                    "| 99  | delete       | 3               |",
                    "+-----+--------------+-----------------+",
                ],
                &run(plan).await
            );
        }
    }

    #[rstest]
    #[case::partitions_and_change_files("cdf-table", 0)]
    #[case::deletion_vectors_and_change_files("cdf-table-with-cdc-and-dvs", 0)]
    #[tokio::test]
    async fn another_process_reads_the_same_change_feed(
        #[case] fixture: &str,
        #[case] from: Version,
    ) {
        for sql in [
            "SELECT * FROM changes",
            "SELECT id, _change_type FROM changes WHERE _commit_version > 1 AND id > 2",
        ] {
            let local = plan(fixture, from, sql).await;
            let received = transported(Arc::clone(&local), &SessionContext::new()).unwrap();
            assert_eq!(text(&received), text(&local));
            let expected = rows(local).await;
            assert!(expected.len() > 5, "{expected:#?}");
            assert_eq!(rows(received).await, expected);
        }
    }

    #[tokio::test]
    async fn a_scan_reads_only_the_columns_and_rows_of_the_query() {
        let plan = plan(THREE_ROW_GROUPS, 0, "SELECT id FROM changes LIMIT 1").await;

        let scans = scans(&plan);
        assert!(!scans.is_empty());
        for scan in scans {
            let text = text(&(Arc::clone(&scan) as _));
            assert!(text.starts_with("DeltaCdfScanExec: file_groups="), "{text}");
            assert!(text.contains("projection=[id], limit=1,"), "{text}");
            assert_eq!(scan.fetch(), Some(1));
            assert_eq!(scan.with_fetch(None).unwrap().fetch(), None);
            assert_eq!(scan.with_fetch(Some(7)).unwrap().fetch(), Some(7));
        }
        let received = transported(plan, &SessionContext::new()).unwrap();
        assert_eq!(run(received).await[0].num_rows(), 1);
    }

    #[tokio::test]
    async fn the_parts_of_a_file_keep_its_selected_rows() {
        let plan = plan(THREE_ROW_GROUPS, 2, "SELECT id FROM changes").await;
        let mut config = SessionConfig::new();
        config.options_mut().optimizer.repartition_file_min_size = 0;

        let mut found = Vec::new();
        for scan in scans(&plan) {
            let parts = scan.repartitioned(3, config.options()).unwrap().unwrap();
            assert!(parts.is::<CdfScanExec>());
            assert_eq!(parts.output_partitioning().partition_count(), 3);
            let received = transported(parts, &SessionContext::new()).unwrap();
            found.extend(rows(received).await);
        }

        found.retain(|line| line.contains(|c: char| c.is_ascii_digit()));
        assert_eq!(
            found,
            [
                "| 100 |", "| 150 |", "| 200 |", "| 299 |", "| 5   |", "| 99  |"
            ]
        );
    }

    #[tokio::test]
    async fn a_scan_is_a_leaf_that_shows_what_its_input_knows() {
        let sql = "SELECT id FROM changes WHERE id > 5";
        let plan = plan(THREE_ROW_GROUPS, 0, sql).await;
        let first_run = rows(Arc::clone(&plan)).await;

        let scan = scans(&plan).remove(0);
        assert_eq!(scan.children().len(), 0);
        let filters = |node: &dyn ExecutionPlan| {
            let mut filters = Vec::new();
            node.apply_expressions(&mut |expression| {
                filters.push(expression.to_string());
                Ok(TreeNodeRecursion::Continue)
            })
            .unwrap();
            filters
        };
        assert!(filters(scan.as_ref()).contains(&"id@0 > 5".to_string()));
        assert_eq!(filters(scan.as_ref()), filters(scan.input.as_ref()));
        let statistics = |node: &dyn ExecutionPlan| {
            node.statistics_from_inputs(&[], &StatisticsArgs::new())
                .unwrap()
        };
        assert_eq!(statistics(scan.as_ref()), statistics(scan.input.as_ref()));
        assert_ne!(statistics(scan.as_ref()), Default::default());
        assert!(scan.metrics().unwrap().output_rows().unwrap() > 0);

        // The partitions of a scan take its files from one queue, which is empty after a run.
        let unused = reset_plan_states(Arc::clone(&plan)).unwrap();
        assert_eq!(text(&unused), text(&plan));
        assert_eq!(rows(unused).await, first_run);

        let recompute = ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
        let unchanged = Arc::clone(&scan)
            .replace_children(vec![], recompute)
            .unwrap();
        assert!(Arc::ptr_eq(&unchanged, &(Arc::clone(&scan) as _)));
        let child: Arc<dyn ExecutionPlan> = Arc::clone(&scan) as _;
        #[expect(deprecated, reason = "the method is still required")]
        let deprecated = Arc::clone(&scan).with_new_children(vec![Arc::clone(&child)]);
        for error in [
            Arc::clone(&scan).replace_children(vec![Arc::clone(&child)], recompute),
            deprecated,
        ] {
            assert_eq!(
                error.unwrap_err().strip_backtrace(),
                "Error during planning: Delta CDF transport: a scan has no children"
            );
        }

        let (codec, converter) = (DeltaExecutionCodec, DefaultPhysicalProtoConverter {});
        let mut bytes = Vec::new();
        codec
            .try_encode(Arc::clone(&child), &mut bytes, &converter)
            .unwrap();
        let context = SessionContext::new().task_ctx();
        assert_eq!(
            codec
                .try_decode(&bytes, &[child], &context, &converter)
                .unwrap_err()
                .strip_backtrace(),
            "Error during planning: Delta physical transport: CDF source has no relational children"
        );
    }

    #[test]
    fn a_changed_file_scan_needs_a_data_source() {
        let error =
            CdfScanExec::of(&EmptyExec::new(Arc::new(arrow_schema::Schema::empty()))).unwrap_err();
        assert_eq!(
            error.strip_backtrace(),
            "Error during planning: Delta CDF transport: a changed file scan is no data source"
        );
    }

    #[tokio::test]
    async fn a_kind_of_change_without_files_has_one_empty_partition() {
        // The table has no change files, and no row was added after version 0.
        let plan = plan(THREE_ROW_GROUPS, 2, "SELECT * FROM changes").await;
        let mut union = None;
        plan.apply(|node| {
            union = union
                .take()
                .or(node.downcast_ref::<UnionExec>().map(|union| {
                    let inputs = union.inputs().iter();
                    inputs
                        .map(|input| {
                            (
                                input.name().to_owned(),
                                input.output_partitioning().partition_count(),
                            )
                        })
                        .collect::<Vec<_>>()
                }));
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        let of = |name: &str, partitions| (name.to_owned(), partitions);
        assert_eq!(
            union.unwrap(),
            [
                of("EmptyExec", 1),
                of("EmptyExec", 1),
                of("DeltaCdfScanExec", 2)
            ]
        );
    }

    #[test]
    fn row_groups_have_an_exact_form() {
        let selection = RowSelection::from(vec![
            RowSelector::select(5),
            RowSelector::skip(1),
            RowSelector::select(94),
        ]);
        let access = [
            RowGroupAccess::Skip,
            RowGroupAccess::Scan,
            RowGroupAccess::Selection(selection),
        ];
        let json = serde_json::to_value(access.each_ref().map(RowGroup::from)).unwrap();
        assert_eq!(
            json,
            serde_json::json!(["Skip", "Scan", {"Selection": [[5, false], [1, true], [94, false]]}])
        );
        let row_groups: Vec<RowGroup> = serde_json::from_value(json).unwrap();
        let restored: Vec<_> = row_groups.into_iter().map(RowGroupAccess::from).collect();
        assert_eq!(restored, access);
    }

    fn capture(scan: &CdfScanExec) -> Result<CdfTransport> {
        CdfTransport::capture(
            scan,
            &DefaultPhysicalProtoConverter {},
            &DeltaExecutionCodec,
        )
    }

    fn encoded(plan: Arc<dyn ExecutionPlan>) -> Vec<u8> {
        PhysicalPlanNode::try_from_physical_plan(plan, &DeltaExecutionCodec)
            .unwrap()
            .encode_to_vec()
    }

    #[tokio::test]
    async fn a_changed_payload_is_refused() {
        let scan = scans(&plan(THREE_ROW_GROUPS, 2, "SELECT id FROM changes").await).remove(0);
        let empty: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(scan.schema()));
        let memory = MemorySourceConfig::try_new_exec(&[vec![]], scan.schema(), None).unwrap();

        type Change = Box<dyn Fn(&mut CdfTransport)>;
        let changes: [(&str, Change); 5] = [
            (
                "a file has another path",
                Box::new(|payload| payload.groups[0][0].path.push('x')),
            ),
            (
                "the number of files in a group has changed",
                Box::new(|payload| payload.groups[0].clear()),
            ),
            (
                "the number of file groups has changed",
                Box::new(|payload| payload.groups.truncate(1)),
            ),
            (
                "the file scan is no data source",
                Box::new(move |payload| payload.input = encoded(Arc::clone(&empty))),
            ),
            (
                "the data source reads no files",
                Box::new(move |payload| payload.input = encoded(Arc::clone(&memory) as _)),
            ),
        ];
        for (reason, change) in changes {
            let mut payload = capture(&scan).unwrap();
            change(&mut payload);
            let error = payload.restore(
                &SessionContext::new().task_ctx(),
                &DefaultPhysicalProtoConverter {},
                &DeltaExecutionCodec,
            );
            assert_eq!(
                error.unwrap_err().strip_backtrace(),
                format!("Error during planning: Delta CDF transport: {reason}")
            );
        }
    }

    #[tokio::test]
    async fn a_file_with_an_unknown_extension_is_refused() {
        let scan = scans(&plan(THREE_ROW_GROUPS, 2, "SELECT id FROM changes").await).remove(0);
        let mut config = file_scan(&scan.input).unwrap().clone();
        let file = config.file_groups[0].files()[0].clone();
        config.file_groups = vec![FileGroup::new(vec![file.with_extension(5_u8)])];
        let scan = CdfScanExec::new(DataSourceExec::from_data_source(config));

        let error = capture(&scan).err().unwrap();

        assert_eq!(
            error.strip_backtrace(),
            "Error during planning: Delta CDF transport: a file has an unknown extension"
        );
    }
}
