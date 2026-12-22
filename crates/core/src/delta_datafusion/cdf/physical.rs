//! The file scans of a change feed, in a form that another process can run.
//!
//! DataFusion's file protobuf leaves out `PartitionedFile::extensions`, where a change feed keeps
//! the rows to read of each file, for example those that a deletion vector removed. The files
//! are also addressed through a store that belongs to the table, which another process does not
//! have. [`CdfScanExec`] carries both, and the DataFusion scan inside it does all the reading.
use std::sync::Arc;

use datafusion::{
    common::{
        DataFusionError, Result, Statistics, config::ConfigOptions, tree_node::TreeNodeRecursion,
    },
    datasource::physical_plan::parquet::{ParquetAccessPlan, RowGroupAccess},
    execution::{TaskContext, object_store::ObjectStoreUrl},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, PhysicalExpr, PlanProperties,
        SendableRecordBatchStream, metrics::MetricsSet, projection::ProjectionExec,
        statistics::StatisticsArgs,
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
use object_store::prefix::PrefixStore;
use parquet::arrow::arrow_reader::{RowSelection, RowSelector};
use prost::Message;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::delta_datafusion::engine::AsObjectStoreUrl;

fn invalid(reason: impl std::fmt::Display) -> DataFusionError {
    DataFusionError::Plan(format!("Delta CDF transport: {reason}"))
}

/// A scan of the files of one kind of change.
///
/// It is a leaf for the optimizer, and offers what the scan inside it can take over.
#[derive(Debug)]
pub(crate) struct CdfScanExec {
    input: Arc<DataSourceExec>,
    table_url: Url,
    /// The store of the table's own directory in this process.
    store_url: ObjectStoreUrl,
}

impl CdfScanExec {
    pub(crate) fn new(
        input: Arc<DataSourceExec>,
        table_url: Url,
        store_url: ObjectStoreUrl,
    ) -> Self {
        Self {
            input,
            table_url,
            store_url,
        }
    }

    /// The same scan with `input`, which DataFusion made from the current one.
    fn with_input(&self, input: &dyn ExecutionPlan) -> Result<Arc<dyn ExecutionPlan>> {
        let input = input
            .downcast_ref::<DataSourceExec>()
            .ok_or_else(|| invalid("a changed file scan is no data source"))?;
        Ok(Arc::new(Self::new(
            Arc::new(input.clone()),
            self.table_url.clone(),
            self.store_url.clone(),
        )))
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

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.is_empty() {
            Ok(self)
        } else {
            Err(invalid("a scan has no children"))
        }
    }

    fn reset_state(self: Arc<Self>) -> Result<Arc<dyn ExecutionPlan>> {
        let input = Arc::clone(&self.input).reset_state()?;
        self.with_input(input.as_ref())
    }

    fn repartitioned(
        &self,
        target_partitions: usize,
        config: &ConfigOptions,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        self.input
            .repartitioned(target_partitions, config)?
            .map(|input| self.with_input(input.as_ref()))
            .transpose()
    }

    fn try_swapping_with_projection(
        &self,
        projection: &ProjectionExec,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        self.input
            .try_swapping_with_projection(projection)?
            .map(|input| self.with_input(input.as_ref()))
            .transpose()
    }

    fn fetch(&self) -> Option<usize> {
        self.input.fetch()
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        let input = self.input.with_fetch(limit)?;
        self.with_input(input.as_ref()).ok()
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
    table_url: Url,
    store_url: String,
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
            table_url: scan.table_url.clone(),
            store_url: scan.store_url.as_str().to_owned(),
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
        let store_url = ObjectStoreUrl::parse(&self.store_url)?;
        self.ensure_table_store(context, &store_url)?;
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
        Ok(Arc::new(CdfScanExec::new(
            Arc::new(input.clone().with_data_source(Arc::new(config))),
            self.table_url,
            store_url,
        )))
    }

    /// Register the store of the table's directory in a process that does not have it.
    ///
    /// It is a view of the store that the process has for the table's location, so it gives no
    /// access that the process did not have before.
    fn ensure_table_store(&self, context: &TaskContext, store_url: &ObjectStoreUrl) -> Result<()> {
        let runtime = context.runtime_env();
        if runtime.object_store(store_url).is_ok() {
            return Ok(());
        }
        let root = runtime.object_store(self.table_url.as_object_store_url())?;
        let directory = crate::logstore::object_store_path(&self.table_url).map_err(invalid)?;
        runtime.register_object_store(
            store_url.as_ref(),
            Arc::new(PrefixStore::new(root, directory)),
        );
        Ok(())
    }
}
