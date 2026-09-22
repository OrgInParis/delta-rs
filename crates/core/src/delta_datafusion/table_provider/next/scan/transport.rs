//! Transport the native, already planned scan. No file discovery or snapshot
//! advancement occurs while decoding; the child retains its exact file groups.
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
    execution::TaskContext,
    physical_plan::{ExecutionPlan, metrics::ExecutionPlanMetricsSet},
    prelude::Expr,
};
use datafusion_datasource::{file_scan_config::FileScanConfig, source::DataSourceExec};
use datafusion_proto::{bytes::Serializeable, generated::datafusion_common::ColumnStats};
use delta_kernel::{ExpressionRef, PredicateRef, schema::SchemaRef as KernelSchemaRef};
use prost::Message;
use serde::{Deserialize, Serialize};

use super::{
    PublicFileIdMap,
    exec::DeltaScanExec,
    exec_meta::DeltaScanMetaExec,
    expr_adapter::DeltaPhysicalExprAdapterFactory,
    plan::{KernelScanPlan, ProjectedScanContract},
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

#[derive(Serialize, Deserialize)]
pub(crate) struct FileState {
    plan: ScanPlan,
    transforms: WireMap<String, ExpressionRef>,
    selection_vectors: WireMap<String, Vec<bool>>,
    public_file_ids: WireMap<String, String>,
}

impl FileState {
    fn capture(
        plan: &KernelScanPlan,
        transforms: &HashMap<String, ExpressionRef>,
        selection: &DashMap<String, Vec<bool>>,
        ids: &PublicFileIdMap,
    ) -> Result<Self> {
        Ok(Self {
            plan: ScanPlan::capture(plan)?,
            transforms: transforms
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            selection_vectors: selection
                .iter()
                .map(|v| (v.key().clone(), v.value().clone()))
                .collect(),
            public_file_ids: ids.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        })
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) enum ScanTransport {
    Data {
        files: FileState,
        statistics: WireMap<String, Vec<u8>>,
    },
    Metadata {
        files: FileState,
        input: Vec<VecDeque<(String, usize)>>,
        file_id_field: Option<FieldRef>,
    },
}

impl ScanTransport {
    pub(crate) fn capture(plan: &dyn ExecutionPlan) -> Result<Option<Self>> {
        if let Some(scan) = plan.downcast_ref::<DeltaScanExec>() {
            return Ok(Some(Self::Data {
                files: FileState::capture(
                    &scan.scan_plan,
                    &scan.transforms,
                    &scan.selection_vectors,
                    &scan.public_file_ids,
                )?,
                statistics: scan
                    .partition_stats
                    .iter()
                    .map(|(name, stats)| (name.clone(), ColumnStats::from(stats).encode_to_vec()))
                    .collect(),
            }));
        }
        if let Some(scan) = plan.downcast_ref::<DeltaScanMetaExec>() {
            return Ok(Some(Self::Metadata {
                files: FileState::capture(
                    &scan.scan_plan,
                    &scan.transforms,
                    &scan.selection_vectors,
                    &scan.public_file_ids,
                )?,
                input: scan.input.clone(),
                file_id_field: scan.file_id_field.clone(),
            }));
        }
        Ok(None)
    }

    pub(crate) fn restore(
        self,
        inputs: &[Arc<dyn ExecutionPlan>],
        ctx: &TaskContext,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        match self {
            Self::Data { files, statistics } => {
                let [input] = inputs else {
                    return Err(invalid("data scan requires one child"));
                };
                // DataFusion's generic Parquet codec does not carry the native
                // expression-adapter factory. Restore it within this Delta scan.
                let input = input
                    .clone()
                    .transform_up(|node| {
                        if let Some(source) = node.downcast_ref::<DataSourceExec>()
                            && let Some(config) =
                                source.data_source().downcast_ref::<FileScanConfig>()
                        {
                            let mut config = config.clone();
                            config.expr_adapter_factory =
                                Some(Arc::new(DeltaPhysicalExprAdapterFactory));
                            return Ok(Transformed::yes(Arc::new(
                                source.clone().with_data_source(Arc::new(config)),
                            )
                                as Arc<dyn ExecutionPlan>));
                        }
                        Ok(Transformed::no(node))
                    })?
                    .data;
                let statistics = statistics
                    .into_iter()
                    .map(|(name, bytes)| {
                        let stats = ColumnStats::decode(bytes.as_slice()).map_err(invalid)?;
                        Ok((name, ColumnStatistics::from(&stats)))
                    })
                    .collect::<Result<_>>()?;
                Ok(Arc::new(DeltaScanExec::new(
                    files.plan.restore(ctx)?,
                    input,
                    Arc::new(files.transforms.into_iter().collect()),
                    Arc::new(files.selection_vectors.into_iter().collect()),
                    Arc::new(files.public_file_ids.into_iter().collect()),
                    statistics,
                    ExecutionPlanMetricsSet::new(),
                )))
            }
            Self::Metadata {
                files,
                input,
                file_id_field,
            } => {
                if !inputs.is_empty() {
                    return Err(invalid("metadata scan has no children"));
                }
                Ok(Arc::new(DeltaScanMetaExec::new(
                    files.plan.restore(ctx)?,
                    input,
                    Arc::new(files.transforms.into_iter().collect()),
                    Arc::new(files.selection_vectors.into_iter().collect()),
                    Arc::new(files.public_file_ids.into_iter().collect()),
                    file_id_field,
                    ExecutionPlanMetricsSet::new(),
                )))
            }
        }
    }
}
