//! A distributed file-production boundary around the native Delta writer.
//! Each execution writes its assigned partition and emits native file actions.
//! It never changes the transaction log. The operation builder owns the commit.
use std::{num::NonZeroU64, sync::Arc};

use arrow_array::{Array, BinaryArray, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::{
    common::{DataFusionError, Result, tree_node::TreeNodeRecursion},
    execution::TaskContext,
    physical_expr::EquivalenceProperties,
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
        PhysicalExpr, PlanProperties, SendableRecordBatchStream,
        execution_plan::{Boundedness, EmissionType},
        stream::RecordBatchStreamAdapter,
    },
};
use delta_kernel::table_properties::DataSkippingNumIndexedCols;
use futures::{TryStreamExt, stream};
use object_store::prefix::PrefixStore;
use serde::{Deserialize, Serialize};

use super::{
    WriterStatsConfig,
    execution::{WriteExecutionPlanMetrics, WriteSinkConfig, execute_write_partition},
    writer_properties::ParquetSettings,
};
use crate::{DeltaResult, delta_datafusion::ColumnMappingState, kernel::Action};

/// Serializable settings, without an object-store handle or credentials.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct WriteSinkTransport {
    store_root: url::Url,
    partition_columns: Vec<String>,
    target_file_size: Option<NonZeroU64>,
    write_batch_size: Option<usize>,
    properties: Option<ParquetSettings>,
    indexed_columns: Option<u64>,
    stats_columns: Option<Vec<String>>,
    column_mapping: Option<ColumnMappingState>,
}

impl WriteSinkTransport {
    fn capture(config: WriteSinkConfig, schema: &SchemaRef) -> DeltaResult<Self> {
        let (physical_schema, partition_columns) = match &config.column_mapping {
            Some(mapping) => (
                mapping.physical_schema(schema),
                mapping.physical_partition_columns(&config.partition_columns)?,
            ),
            None => (schema.clone(), config.partition_columns.clone()),
        };
        let file_schema = crate::writer::utils::arrow_schema_without_partitions(
            &physical_schema,
            &partition_columns,
        );
        let properties = config
            .writer_properties
            .as_ref()
            .map(|properties| ParquetSettings::capture(properties, &file_schema))
            .transpose()?;
        Ok(Self {
            store_root: config.store_root,
            partition_columns: config.partition_columns,
            target_file_size: config.target_file_size,
            write_batch_size: config.write_batch_size,
            properties,
            indexed_columns: match config.writer_stats_config.num_indexed_cols {
                DataSkippingNumIndexedCols::AllColumns => None,
                DataSkippingNumIndexedCols::NumColumns(count) => Some(count),
            },
            stats_columns: config.writer_stats_config.stats_columns,
            column_mapping: config.column_mapping,
        })
    }

    fn restore(&self, context: &TaskContext) -> DeltaResult<WriteSinkConfig> {
        // Registry installation is the embedding application's authorization
        // boundary. Never create a store from ambient credentials in this codec.
        let store = context
            .runtime_env()
            .object_store_registry
            .get_store(&self.store_root)?;
        let prefix = crate::logstore::object_store_path(&self.store_root)?;
        Ok(WriteSinkConfig {
            store_root: self.store_root.clone(),
            object_store: Arc::new(PrefixStore::new(store, prefix)),
            partition_columns: self.partition_columns.clone(),
            target_file_size: self.target_file_size,
            write_batch_size: self.write_batch_size,
            writer_properties: self
                .properties
                .as_ref()
                .map(ParquetSettings::restore)
                .transpose()?,
            writer_stats_config: WriterStatsConfig::new(
                self.indexed_columns
                    .map(DataSkippingNumIndexedCols::NumColumns)
                    .unwrap_or(DataSkippingNumIndexedCols::AllColumns),
                self.stats_columns.clone(),
            ),
            column_mapping: self.column_mapping.clone(),
        })
    }
}

fn result_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("action", DataType::Binary, true),
        Field::new("scan_time_ms", DataType::UInt64, false),
        Field::new("write_time_ms", DataType::UInt64, false),
    ]))
}

/// Native file writer for one assigned input partition. Rows leave the worker
/// only as file actions; normal data and CDF use the same native writer paths.
#[derive(Debug)]
pub struct DeltaWriteExec {
    input: Arc<dyn ExecutionPlan>,
    pub(crate) config: WriteSinkTransport,
    pub(crate) contains_cdc: bool,
    properties: Arc<PlanProperties>,
}

impl DeltaWriteExec {
    /// Construct from the already-validated plan supplied to WriteExecutor.
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        config: WriteSinkConfig,
        contains_cdc: bool,
    ) -> DeltaResult<Self> {
        let config = WriteSinkTransport::capture(config, &input.schema())?;
        Ok(Self::from_transport(input, config, contains_cdc))
    }

    pub(crate) fn from_transport(
        input: Arc<dyn ExecutionPlan>,
        config: WriteSinkTransport,
        contains_cdc: bool,
    ) -> Self {
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(result_schema()),
            Partitioning::UnknownPartitioning(input.output_partitioning().partition_count()),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Self {
            input,
            config,
            contains_cdc,
            properties,
        }
    }
}

impl DisplayAs for DeltaWriteExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("DeltaWriteExec")
    }
}

impl ExecutionPlan for DeltaWriteExec {
    fn name(&self) -> &str {
        "DeltaWriteExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input]: [Arc<dyn ExecutionPlan>; 1] = children
            .try_into()
            .map_err(|_| DataFusionError::Plan("DeltaWriteExec requires one input".into()))?;
        Ok(Arc::new(Self::from_transport(
            input,
            self.config.clone(),
            self.contains_cdc,
        )))
    }
    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.clone();
        let config = self.config.restore(&context)?;
        let contains_cdc = self.contains_cdc;
        let stream = stream::once(async move {
            let (actions, metrics) =
                execute_write_partition(context, input, partition, config, contains_cdc).await?;
            // A separate marker also represents a successful zero-file write.
            // Keep action batches bounded rather than one giant JSON result.
            let mut batches = vec![Ok(RecordBatch::try_new(
                result_schema(),
                vec![
                    Arc::new(BinaryArray::from(vec![None::<&[u8]>])),
                    Arc::new(UInt64Array::from(vec![metrics.scan_time_ms])),
                    Arc::new(UInt64Array::from(vec![metrics.write_time_ms])),
                ],
            )?)];
            for chunk in actions.chunks(128) {
                let bytes = chunk
                    .iter()
                    .map(serde_json::to_vec)
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|error| DataFusionError::External(Box::new(error)))?;
                batches.push(Ok(RecordBatch::try_new(
                    result_schema(),
                    vec![
                        Arc::new(BinaryArray::from_iter_values(bytes.iter())),
                        Arc::new(UInt64Array::from(vec![0; bytes.len()])),
                        Arc::new(UInt64Array::from(vec![0; bytes.len()])),
                    ],
                )?));
            }
            Ok::<_, DataFusionError>(stream::iter(batches))
        })
        .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            result_schema(),
            stream,
        )))
    }
}

/// Decode only native writer output. The caller must first establish successful
/// distributed execution and may then return actions to the native builder.
pub fn decode_write_result(
    batch: &RecordBatch,
) -> Result<(Vec<Action>, WriteExecutionPlanMetrics)> {
    if batch.schema() != result_schema() {
        return Err(DataFusionError::Execution(
            "Unexpected Delta writer result schema".into(),
        ));
    }
    let actions = batch
        .column(0)
        .as_any()
        .downcast_ref::<BinaryArray>()
        .ok_or_else(|| DataFusionError::Execution("Invalid Delta action array".into()))?;
    let scans = batch
        .column(1)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| DataFusionError::Execution("Invalid Delta scan time array".into()))?;
    let writes = batch
        .column(2)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| DataFusionError::Execution("Invalid Delta write time array".into()))?;
    if scans.null_count() != 0 || writes.null_count() != 0 {
        return Err(DataFusionError::Execution(
            "Null Delta writer timing".into(),
        ));
    }
    let mut result = Vec::new();
    for bytes in actions.iter().flatten() {
        let action = serde_json::from_slice(bytes)
            .map_err(|error| DataFusionError::External(Box::new(error)))?;
        if !matches!(&action, Action::Add(_) | Action::Cdc(_)) {
            return Err(DataFusionError::Execution(
                "File writer returned a transaction action".into(),
            ));
        }
        result.push(action);
    }
    Ok((
        result,
        WriteExecutionPlanMetrics {
            scan_time_ms: scans.values().iter().copied().max().unwrap_or(0),
            write_time_ms: writes.values().iter().copied().max().unwrap_or(0),
        },
    ))
}
