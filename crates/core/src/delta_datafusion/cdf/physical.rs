//! Preserve native CDF file selections across physical-plan serialization.
//!
//! DataFusion's file protobuf omits `PartitionedFile::extensions`. CDF uses
//! that field for `ParquetAccessPlan`, including deletion-vector row masks.
//! This node retains that state; all reading remains in the native child plan.
use std::sync::Arc;

use crate::delta_datafusion::engine::AsObjectStoreUrl;
use datafusion::datasource::physical_plan::parquet::{ParquetAccessPlan, RowGroupAccess};
use datafusion::{
    common::{
        DataFusionError, Result,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    execution::{TaskContext, object_store::ObjectStoreUrl},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, PhysicalExpr, PlanProperties,
        SendableRecordBatchStream,
    },
};
use datafusion_datasource::{
    file_groups::FileGroup, file_scan_config::FileScanConfig, source::DataSourceExec,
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

fn invalid(reason: impl std::fmt::Display) -> DataFusionError {
    DataFusionError::Plan(format!("Delta CDF transport: {reason}"))
}

#[derive(Debug)]
pub(crate) struct CdfScanExec {
    input: Arc<DataSourceExec>,
    table_url: Url,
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
}

impl DisplayAs for CdfScanExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("DeltaCdfScanExec")
    }
}

impl ExecutionPlan for CdfScanExec {
    fn name(&self) -> &str {
        "DeltaCdfScanExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }
    // This is a source leaf. Its native Parquet source, store binding and file
    // access plans form one transport unit, not separate relational stages.
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }
    fn repartitioned(
        &self,
        count: usize,
        config: &datafusion::common::config::ConfigOptions,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        self.input
            .repartitioned(count, config)?
            .map(|input| {
                let source = input
                    .downcast_ref::<DataSourceExec>()
                    .ok_or_else(|| invalid("native repartition did not return a data source"))?;
                Ok(Arc::new(Self::new(
                    Arc::new(source.clone()),
                    self.table_url.clone(),
                    self.store_url.clone(),
                )) as Arc<dyn ExecutionPlan>)
            })
            .transpose()
    }
    fn apply_expressions(
        &self,
        visitor: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        self.input.apply_expressions(visitor)
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(invalid("CDF source cannot accept relational children"));
        }
        Ok(self)
    }
    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<datafusion::common::Statistics>],
        args: &datafusion::physical_plan::statistics::StatisticsArgs,
    ) -> Result<Arc<datafusion::common::Statistics>> {
        self.input.statistics_from_inputs(input_stats, args)
    }
    fn metrics(&self) -> Option<datafusion::physical_plan::metrics::MetricsSet> {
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

#[derive(Serialize, Deserialize)]
enum RowGroup {
    Skip,
    Scan,
    Selection(Vec<(usize, bool)>),
}

type AccessPlan = Vec<RowGroup>;

#[derive(Serialize, Deserialize)]
struct FileScan {
    /// Exact file-group/file order from the native child protobuf.
    groups: Vec<Vec<(String, Option<AccessPlan>)>>,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct CdfTransport {
    table_url: Url,
    store_url: String,
    scans: Vec<FileScan>,
    input: Vec<u8>,
}

impl CdfTransport {
    pub(crate) fn capture(
        scan: &CdfScanExec,
        converter: &dyn PhysicalProtoConverterExtension,
        codec: &dyn PhysicalExtensionCodec,
    ) -> Result<Self> {
        let mut scans = Vec::new();
        let input: Arc<dyn ExecutionPlan> = scan.input.clone();
        input.apply(|node| {
            if let Some(source) = node.downcast_ref::<DataSourceExec>()
                && let Some(config) = source.data_source().downcast_ref::<FileScanConfig>()
            {
                let groups = config
                    .file_groups
                    .iter()
                    .map(|group| {
                        group
                            .iter()
                            .map(|file| {
                                let access = file.extensions.get::<ParquetAccessPlan>();
                                if file.extensions.len() != usize::from(access.is_some()) {
                                    return Err(invalid("unrecognized CDF file extension"));
                                }
                                let access = access.map(|access| {
                                    access
                                        .inner()
                                        .iter()
                                        .map(|group| match group {
                                            RowGroupAccess::Skip => RowGroup::Skip,
                                            RowGroupAccess::Scan => RowGroup::Scan,
                                            RowGroupAccess::Selection(selection) => {
                                                let selectors: Vec<RowSelector> =
                                                    selection.clone().into();
                                                RowGroup::Selection(
                                                    selectors
                                                        .into_iter()
                                                        .map(|s| (s.row_count, s.skip))
                                                        .collect(),
                                                )
                                            }
                                        })
                                        .collect()
                                });
                                Ok((file.object_meta.location.to_string(), access))
                            })
                            .collect::<Result<Vec<_>>>()
                    })
                    .collect::<Result<Vec<_>>>()?;
                scans.push(FileScan { groups });
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        let input =
            PhysicalPlanNode::try_from_physical_plan_with_converter(input, codec, converter)?
                .encode_to_vec();
        Ok(Self {
            table_url: scan.table_url.clone(),
            store_url: scan.store_url.as_str().to_owned(),
            scans,
            input,
        })
    }

    pub(crate) fn restore(
        self,
        context: &TaskContext,
        converter: &dyn PhysicalProtoConverterExtension,
        codec: &dyn PhysicalExtensionCodec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let store_url = ObjectStoreUrl::parse(&self.store_url)?;
        if context.runtime_env().object_store(&store_url).is_err() {
            // Resolve only through the session's existing object-store registry.
            // No credentials, environment-based cloud-store construction or
            // ungoverned fallback is part of plan decoding.
            let root = context
                .runtime_env()
                .object_store(self.table_url.as_object_store_url())?;
            let prefix = crate::logstore::object_store_path(&self.table_url).map_err(invalid)?;
            context.runtime_env().register_object_store(
                store_url.as_ref(),
                Arc::new(PrefixStore::new(root, prefix)),
            );
        }
        let input = converter.proto_to_execution_plan(
            &PhysicalPlanNode::decode(self.input.as_slice()).map_err(invalid)?,
            &PhysicalPlanDecodeContext::new(context, codec),
        )?;
        let mut scans = self.scans.into_iter();
        let input = input
            .transform_down(|node| {
                if let Some(source) = node.downcast_ref::<DataSourceExec>()
                    && let Some(config) = source.data_source().downcast_ref::<FileScanConfig>()
                {
                    let scan = scans
                        .next()
                        .ok_or_else(|| invalid("missing file scan state"))?;
                    if scan.groups.len() != config.file_groups.len() {
                        return Err(invalid("file group count changed"));
                    }
                    let mut config = config.clone();
                    let mut restored = Vec::new();
                    for (group, masks) in config.file_groups.iter().zip(scan.groups) {
                        if group.len() != masks.len() {
                            return Err(invalid("file count changed"));
                        }
                        let files = group
                            .iter()
                            .cloned()
                            .zip(masks)
                            .map(|(mut file, (path, mask))| {
                                if file.object_meta.location.as_ref() != path {
                                    return Err(invalid("file identity changed"));
                                }
                                if let Some(groups) = mask {
                                    file.extensions.insert(ParquetAccessPlan::new(
                                        groups
                                            .into_iter()
                                            .map(|group| match group {
                                                RowGroup::Skip => RowGroupAccess::Skip,
                                                RowGroup::Scan => RowGroupAccess::Scan,
                                                RowGroup::Selection(selectors) => {
                                                    RowGroupAccess::Selection(RowSelection::from(
                                                        selectors
                                                            .into_iter()
                                                            .map(|(row_count, skip)| RowSelector {
                                                                row_count,
                                                                skip,
                                                            })
                                                            .collect::<Vec<_>>(),
                                                    ))
                                                }
                                            })
                                            .collect(),
                                    ));
                                }
                                Ok(file)
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let mut rebuilt = FileGroup::new(files);
                        if let Some(stats) = group.file_statistics(None) {
                            rebuilt = rebuilt.with_statistics(Arc::new(stats.clone()));
                        }
                        restored.push(rebuilt);
                    }
                    config.file_groups = restored;
                    return Ok(Transformed::yes(Arc::new(
                        source.clone().with_data_source(Arc::new(config)),
                    )
                        as Arc<dyn ExecutionPlan>));
                }
                Ok(Transformed::no(node))
            })?
            .data;
        if scans.next().is_some() {
            return Err(invalid("unused file scan state"));
        }
        let source = input
            .downcast_ref::<DataSourceExec>()
            .ok_or_else(|| invalid("CDF transport did not contain a native data source"))?;
        Ok(Arc::new(CdfScanExec::new(
            Arc::new(source.clone()),
            self.table_url,
            store_url,
        )))
    }
}
