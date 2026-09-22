use std::num::NonZeroU64;
use std::sync::{Arc, OnceLock};

use arrow::datatypes::Schema;
use arrow_array::RecordBatch;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::ToDFSchema;
use datafusion::datasource::MemTable;
use datafusion::execution::context::SessionContext;
use datafusion::logical_expr::{Expr, col, lit, when};
use datafusion::physical_expr::expressions::col as physical_col;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, Partitioning, SendableRecordBatchStream,
    execute_stream_partitioned,
};
use delta_kernel::engine::arrow_conversion::TryIntoKernel as _;
use delta_kernel::table_configuration::TableConfiguration;
use futures::{StreamExt as _, TryStreamExt as _};
use object_store::prefix::PrefixStore;
use parquet::file::properties::WriterProperties;
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tracing::log::*;
use uuid::Uuid;

use super::writer::{DeltaWriter, WriterConfig};
use crate::DeltaTableError;
use crate::delta_datafusion::{
    ColumnMappingState, DataValidationExec, generated_columns_to_exprs, validation_predicates,
};
use crate::errors::DeltaResult;
use crate::kernel::{Action, Add, AddCDCFile, EagerSnapshot, StructType, StructTypeExt};
use crate::logstore::{LogStore, ObjectStoreRef};
use crate::operations::cdc::CDC_COLUMN_NAME;
use crate::operations::write::WriterStatsConfig;

const DEFAULT_WRITER_BATCH_CHANNEL_SIZE: usize = 10;
const WRITER_TASK_CLOSED_UNEXPECTEDLY_MSG: &str = "Writer task closed unexpectedly";

fn parse_channel_size(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.parse::<usize>().ok())
        .filter(|size| *size > 0)
        .unwrap_or(DEFAULT_WRITER_BATCH_CHANNEL_SIZE)
}

fn channel_size() -> usize {
    static CHANNEL_SIZE: OnceLock<usize> = OnceLock::new();
    *CHANNEL_SIZE.get_or_init(|| {
        parse_channel_size(
            std::env::var("DELTARS_WRITER_BATCH_CHANNEL_SIZE")
                .ok()
                .as_deref(),
        )
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::pin::Pin;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use std::task::{Context, Poll};
    use std::time::Duration;

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use datafusion::common::Result as DataFusionResult;
    use datafusion::error::DataFusionError;
    use datafusion::physical_plan::{RecordBatchStream, stream::RecordBatchStreamAdapter};
    use delta_kernel::table_properties::DataSkippingNumIndexedCols;
    use futures::{Stream, stream};
    use object_store::memory::InMemory;

    use super::{
        DEFAULT_WRITER_BATCH_CHANNEL_SIZE, ObjectStoreRef, SendableRecordBatchStream,
        WRITER_TASK_CLOSED_UNEXPECTEDLY_MSG, WriterConfig, parse_channel_size, write_streams,
    };

    #[test]
    fn channel_size_zero_falls_back_to_default() {
        assert_eq!(
            parse_channel_size(Some("0")),
            DEFAULT_WRITER_BATCH_CHANNEL_SIZE
        );
    }

    #[test]
    fn channel_size_positive_value_is_used() {
        assert_eq!(parse_channel_size(Some("8")), 8);
    }

    #[test]
    fn channel_size_invalid_value_falls_back_to_default() {
        assert_eq!(
            parse_channel_size(Some("abc")),
            DEFAULT_WRITER_BATCH_CHANNEL_SIZE
        );
    }

    #[test]
    fn channel_size_missing_value_falls_back_to_default() {
        assert_eq!(parse_channel_size(None), DEFAULT_WRITER_BATCH_CHANNEL_SIZE);
    }

    fn write_streams_schema() -> Arc<ArrowSchema> {
        Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            true,
        )]))
    }

    fn write_streams_config(schema: Arc<ArrowSchema>) -> WriterConfig {
        WriterConfig::new(
            schema,
            vec![],
            None,
            Some(NonZeroU64::new(1024).unwrap()),
            Some(1024),
            DataSkippingNumIndexedCols::NumColumns(32),
            None,
        )
    }

    fn write_streams_object_store() -> ObjectStoreRef {
        Arc::new(InMemory::new()) as ObjectStoreRef
    }

    struct PendingDropStream {
        schema: Arc<ArrowSchema>,
        dropped: Arc<AtomicBool>,
    }

    impl Drop for PendingDropStream {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    impl Stream for PendingDropStream {
        type Item = DataFusionResult<RecordBatch>;

        fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Poll::Pending
        }
    }

    impl RecordBatchStream for PendingDropStream {
        fn schema(&self) -> Arc<ArrowSchema> {
            self.schema.clone()
        }
    }

    #[tokio::test]
    async fn test_write_streams_aborts_workers_when_writer_fails() {
        let expected_schema = write_streams_schema();
        let config = write_streams_config(expected_schema.clone());

        let dropped = Arc::new(AtomicBool::new(false));
        let pending_stream: SendableRecordBatchStream = Box::pin(PendingDropStream {
            schema: expected_schema,
            dropped: dropped.clone(),
        });

        let bad_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int64,
            true,
        )]));
        let bad_batch = RecordBatch::try_new(
            bad_schema.clone(),
            vec![Arc::new(Int64Array::from(vec![1_i64]))],
        )
        .unwrap();
        let failing_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            bad_schema,
            stream::iter(vec![Ok::<RecordBatch, datafusion::error::DataFusionError>(
                bad_batch,
            )]),
        ));

        let object_store = write_streams_object_store();
        let result =
            write_streams(vec![pending_stream, failing_stream], object_store, config).await;

        let err = result
            .expect_err("expected writer failure when stream schema mismatches writer config");
        let err_msg = err.to_string();
        assert!(
            err_msg.contains("Unexpected Arrow schema"),
            "expected writer schema mismatch error, got: {err_msg}"
        );
        assert!(
            !err_msg.contains(WRITER_TASK_CLOSED_UNEXPECTEDLY_MSG),
            "expected primary writer failure, got channel-close fallback: {err_msg}"
        );
        assert!(
            dropped.load(Ordering::SeqCst),
            "expected pending worker stream to be dropped when writer fails"
        );
    }

    #[tokio::test]
    async fn test_write_streams_does_not_hang_when_worker_fails() {
        let expected_schema = write_streams_schema();
        let config = write_streams_config(expected_schema.clone());

        let dropped = Arc::new(AtomicBool::new(false));
        let pending_stream: SendableRecordBatchStream = Box::pin(PendingDropStream {
            schema: expected_schema.clone(),
            dropped: dropped.clone(),
        });

        let failing_worker_stream: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(
                expected_schema,
                stream::iter(vec![Err::<RecordBatch, DataFusionError>(
                    DataFusionError::Execution("worker stream failed".to_string()),
                )]),
            ));

        let object_store = write_streams_object_store();
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            write_streams(
                vec![pending_stream, failing_worker_stream],
                object_store,
                config,
            ),
        )
        .await;

        assert!(
            result.is_ok(),
            "write_streams hung waiting for writer completion"
        );
        let result = result.unwrap();
        assert!(result.is_err(), "expected worker stream failure to surface");
        assert!(
            dropped.load(Ordering::SeqCst),
            "expected pending stream to be dropped when a worker fails"
        );
    }
}

/// Cap on concurrent writer tasks. Each writer holds open multipart uploads
/// and in-memory buffers, so more writers means higher memory and FD usage.
/// Defaults to `num_cpus` (matching DataFusion's `target_partitions`),
/// clamped to [1, 128]. Override via `DELTARS_MAX_CONCURRENT_WRITERS`.
fn max_concurrent_writers() -> usize {
    static MAX_WRITERS: OnceLock<usize> = OnceLock::new();
    *MAX_WRITERS.get_or_init(|| {
        std::env::var("DELTARS_MAX_CONCURRENT_WRITERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(num_cpus::get)
            .clamp(1, 128)
    })
}

/// Metrics captured from execution
#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct WriteExecutionPlanMetrics {
    /// Elapsed scan time, excluding the concurrent writers' critical path.
    pub scan_time_ms: u64,
    /// Native writer time on the execution's critical path.
    pub write_time_ms: u64,
}

/// Native file-writer settings supplied after Delta has planned validation.
#[derive(Clone)]
pub struct WriteSinkConfig {
    /// Logical table partition columns; native column mapping resolves names.
    pub partition_columns: Vec<String>,
    /// Already-authorized table-relative store. This handle is never serialized.
    pub object_store: ObjectStoreRef,
    /// Canonical root corresponding to the authorized, table-relative store.
    /// Workers resolve this through their configured object-store registry;
    /// the URL contains no credentials and grants no access by itself.
    pub store_root: url::Url,
    /// Native target size for produced data files.
    pub target_file_size: Option<NonZeroU64>,
    /// Native writer batch size override.
    pub write_batch_size: Option<usize>,
    /// Exact Parquet writer settings for this operation.
    pub writer_properties: Option<WriterProperties>,
    /// Native Delta statistics selection.
    pub writer_stats_config: WriterStatsConfig,
    pub(crate) column_mapping: Option<ColumnMappingState>,
}

impl std::fmt::Debug for WriteSinkConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WriteSinkConfig")
            .field("partition_columns", &self.partition_columns)
            .field("target_file_size", &self.target_file_size)
            .field("write_batch_size", &self.write_batch_size)
            .field("column_mapping", &self.column_mapping.is_some())
            .finish_non_exhaustive()
    }
}

/// Injected file execution, after native validation has been added and before
/// native commit construction. This does not grant access or commit a table.
/// Distributed implementations must return only winning attempt actions and
/// restore native operation observations before returning to the builder.
#[async_trait::async_trait]
pub trait WriteExecutor: std::fmt::Debug + Send + Sync {
    /// Execute the validated plan and return native file actions before commit.
    async fn execute(
        &self,
        session: &dyn Session,
        plan: Arc<dyn ExecutionPlan>,
        config: WriteSinkConfig,
        contains_cdc: bool,
    ) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)>;
}

/// A typed SessionConfig extension, scoped to the native execution session.
#[derive(Debug, Clone)]
pub struct WriteExecution(pub Arc<dyn WriteExecutor>);

async fn execute_write(
    session: &dyn Session,
    plan: Arc<dyn ExecutionPlan>,
    config: WriteSinkConfig,
    contains_cdc: bool,
) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)> {
    match session.config().get_extension::<WriteExecution>() {
        Some(execution) => {
            execution
                .0
                .execute(session, plan, config, contains_cdc)
                .await
        }
        None => execute_write_locally(session, plan, config, contains_cdc).await,
    }
}

/// Execute an already validated write with native writers. Worker sessions use
/// this explicitly so an installed coordinator hook cannot resubmit recursively.
/// Callers must retain the native validation plan supplied to WriteExecutor.
pub async fn execute_write_locally(
    session: &dyn Session,
    plan: Arc<dyn ExecutionPlan>,
    config: WriteSinkConfig,
    contains_cdc: bool,
) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)> {
    if contains_cdc {
        write_cdc_plan(session.task_ctx(), plan, config, None).await
    } else {
        write_data_plan(session.task_ctx(), plan, config, None).await
    }
}

/// Write exactly one assigned physical partition with the existing native
/// writers. Distribution and partition assignment belong to the caller. This
/// entry point does not repartition or execute sibling task partitions.
pub async fn execute_write_partition(
    context: Arc<datafusion::execution::TaskContext>,
    plan: Arc<dyn ExecutionPlan>,
    partition: usize,
    config: WriteSinkConfig,
    contains_cdc: bool,
) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)> {
    if contains_cdc {
        write_cdc_plan(context, plan, config, Some(partition)).await
    } else {
        write_data_plan(context, plan, config, Some(partition)).await
    }
}

fn writer_streams(
    plan: Arc<dyn ExecutionPlan>,
    context: Arc<datafusion::execution::TaskContext>,
    partition: Option<usize>,
    repartition: bool,
) -> DeltaResult<Vec<SendableRecordBatchStream>> {
    match partition {
        Some(partition) => Ok(vec![plan.execute(partition, context)?]),
        None => {
            let plan = if repartition { repartition_for_writers(plan)? } else { plan };
            Ok(execute_stream_partitioned(plan, context)?)
        }
    }
}

/// Apply column mapping to a write plan: wrap it so its batches are emitted physically, translate
/// partition columns to physical names, and request a random file prefix. No-op (returns its
/// inputs) when `column_mapping` is `None`.
fn apply_column_mapping_to_plan(
    plan: Arc<dyn ExecutionPlan>,
    partition_columns: Vec<String>,
    column_mapping: &Option<ColumnMappingState>,
) -> DeltaResult<(Arc<dyn ExecutionPlan>, Vec<String>, Option<usize>)> {
    match column_mapping {
        None => Ok((plan, partition_columns, None)),
        Some(state) => {
            let plan = state.wrap_plan(plan)?;
            let physical_partition_columns =
                state.physical_partition_columns(&partition_columns)?;
            Ok((
                plan,
                physical_partition_columns,
                Some(state.random_prefix_length()),
            ))
        }
    }
}

/// Metrics captured from draining streams through a writer.
#[derive(Debug, Default)]
pub(crate) struct WriteStreamMetrics {
    pub rows_written: u64,
    pub write_time_ms: u64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn write_execution_plan_cdc(
    snapshot: Option<&EagerSnapshot>,
    session: &dyn Session,
    plan: Arc<dyn ExecutionPlan>,
    partition_columns: Vec<String>,
    object_store: ObjectStoreRef,
    store_root: &url::Url,
    target_file_size: Option<NonZeroU64>,
    write_batch_size: Option<usize>,
    writer_properties: Option<WriterProperties>,
    writer_stats_config: WriterStatsConfig,
) -> DeltaResult<Vec<Action>> {
    let cdc_store = Arc::new(PrefixStore::new(object_store, "_change_data"));
    let mut cdc_root = store_root.clone();
    cdc_root.path_segments_mut().map_err(|_| DeltaTableError::Generic(
        "Delta write root cannot contain path segments".into()
    ))?.pop_if_empty().push("_change_data").push("");

    Ok(write_execution_plan(
        snapshot,
        session,
        plan,
        partition_columns,
        cdc_store,
        &cdc_root,
        target_file_size,
        write_batch_size,
        writer_properties,
        writer_stats_config,
    )
    .await?
    .into_iter()
    .map(|add| {
        // Modify add actions into CDC actions
        match add {
            Action::Add(add) => {
                Action::Cdc(AddCDCFile {
                    // This is a gnarly hack, but the action needs the nested path, not the
                    // path inside the prefixed store
                    path: format!("_change_data/{}", add.path),
                    size: add.size,
                    partition_values: add.partition_values,
                    data_change: false,
                    tags: add.tags,
                })
            }
            _ => panic!("Expected Add action"),
        }
    })
    .collect::<Vec<_>>())
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn write_execution_plan(
    snapshot: Option<&EagerSnapshot>,
    session: &dyn Session,
    plan: Arc<dyn ExecutionPlan>,
    partition_columns: Vec<String>,
    object_store: ObjectStoreRef,
    store_root: &url::Url,
    target_file_size: Option<NonZeroU64>,
    write_batch_size: Option<usize>,
    writer_properties: Option<WriterProperties>,
    writer_stats_config: WriterStatsConfig,
) -> DeltaResult<Vec<Action>> {
    let (actions, _) = write_execution_plan_v2(
        snapshot,
        session,
        plan,
        partition_columns,
        object_store,
        store_root,
        target_file_size,
        write_batch_size,
        writer_properties,
        writer_stats_config,
        None,
        false,
        None,
    )
    .await?;
    Ok(actions)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn write_execution_plan_v2(
    snapshot: Option<&EagerSnapshot>,
    session: &dyn Session,
    plan: Arc<dyn ExecutionPlan>,
    partition_columns: Vec<String>,
    object_store: ObjectStoreRef,
    store_root: &url::Url,
    target_file_size: Option<NonZeroU64>,
    write_batch_size: Option<usize>,
    writer_properties: Option<WriterProperties>,
    writer_stats_config: WriterStatsConfig,
    predicate: Option<Expr>,
    contains_cdc: bool,
    insert_marker_column: Option<String>,
) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)> {
    // We always take the plan Schema since the data may contain Large/View arrow types,
    // the schema and batches were prior constructed with this in mind.
    let schema = plan.schema();
    let mut validations = if let Some(snapshot) = snapshot {
        validation_predicates(
            session,
            &plan.schema().to_dfschema()?,
            snapshot.table_configuration(),
        )?
    } else {
        debug!(
            "Using plan schema to derive generated columns, since no snapshot was provided. Implies first write."
        );
        let delta_schema: StructType = schema.as_ref().try_into_kernel()?;
        let df_schema = schema.clone().to_dfschema()?;
        generated_columns_to_exprs(session, &df_schema, &delta_schema.get_generated_columns()?)?
    };

    if let Some(mut pred) = predicate {
        // DataRescue uses an internal insert-marker column; CDC-only plans rely on `_change_type`.
        // A rewrite plan never needs both paths at once.
        if let Some(insert_marker_column) = insert_marker_column.as_ref() {
            pred = when(col(insert_marker_column).eq(lit(true)), pred).otherwise(lit(true))?;
        } else if contains_cdc {
            pred = when(col(CDC_COLUMN_NAME).eq(lit("insert")), pred).otherwise(lit(true))?;
        }
        validations.push(pred);
    }

    let mut plan = DataValidationExec::try_new_with_predicates(session, plan, validations)?;
    if let Some(insert_marker_column) = insert_marker_column.as_ref() {
        plan = drop_internal_column(plan, insert_marker_column)?;
    }

    let sink_config = WriteSinkConfig {
        partition_columns,
        object_store,
        store_root: store_root.clone(),
        target_file_size,
        write_batch_size,
        writer_properties,
        writer_stats_config,
        column_mapping: snapshot
            .and_then(|s| ColumnMappingState::from_table_config(s.table_configuration())),
    };

    execute_write(session, plan, sink_config, contains_cdc).await
}

fn drop_internal_column(
    plan: Arc<dyn ExecutionPlan>,
    column: &str,
) -> DeltaResult<Arc<dyn ExecutionPlan>> {
    let schema = plan.schema();
    let expressions: Vec<_> = schema
        .fields()
        .iter()
        .filter(|field| field.name() != column)
        .map(|field| {
            physical_col(field.name(), &schema)
                .map(|expr| (expr, field.name().clone()))
                .map_err(DeltaTableError::from)
        })
        .collect::<DeltaResult<_>>()?;

    if expressions.len() == schema.fields().len() {
        return Ok(plan);
    }

    Ok(Arc::new(ProjectionExec::try_new(expressions, plan)?))
}

pub(crate) async fn write_exec_plan(
    session: &dyn Session,
    log_store: &dyn LogStore,
    table_config: &TableConfiguration,
    exec: Arc<dyn ExecutionPlan>,
    operation_id: Option<Uuid>,
    target_file_size: Option<NonZeroU64>,
    write_as_cdc: bool,
    writer_properties: Option<WriterProperties>,
) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)> {
    let writer_properties = match writer_properties {
        Some(props) => props,
        None => session
            .config_options()
            .execution
            .parquet
            .into_writer_properties_builder()?
            .build(),
    };
    let stats_config = WriterStatsConfig::from_config(table_config);
    let object_store = log_store.object_store(operation_id);
    let sink_config = WriteSinkConfig {
        partition_columns: table_config.metadata().partition_columns().to_vec(),
        object_store,
        store_root: log_store.config().location().clone(),
        target_file_size,
        write_batch_size: None,
        writer_properties: Some(writer_properties),
        writer_stats_config: stats_config,
        column_mapping: ColumnMappingState::from_table_config(table_config),
    };

    execute_write(session, exec, sink_config, write_as_cdc).await
}

/// Drain one or more streams through a single [`DeltaWriter`].
///
/// Each stream is consumed by its own worker task and forwarded over an mpsc channel
/// to a single writer task to preserve backpressure and streaming semantics.
pub(crate) async fn write_streams(
    streams: Vec<SendableRecordBatchStream>,
    object_store: ObjectStoreRef,
    config: WriterConfig,
) -> DeltaResult<(Vec<Add>, WriteStreamMetrics)> {
    let worker_count = streams.len();
    let (tx, mut rx) = mpsc::channel::<RecordBatch>(channel_size());

    let mut writer_handle = tokio::task::spawn(async move {
        let mut writer = DeltaWriter::new(object_store, config);
        let mut total_write_ms: u64 = 0;
        let mut rows_written: u64 = 0;
        while let Some(batch) = rx.recv().await {
            rows_written += batch.num_rows() as u64;
            let wstart = std::time::Instant::now();
            writer.write(&batch).await?;
            total_write_ms += wstart.elapsed().as_millis() as u64;
        }
        let adds = writer.close().await?;
        Ok::<(Vec<Add>, u64, u64), DeltaTableError>((adds, total_write_ms, rows_written))
    });

    let mut worker_set = JoinSet::new();
    for mut stream in streams {
        let tx_clone = tx.clone();
        worker_set.spawn(async move {
            while let Some(maybe_batch) = stream.next().await {
                let batch = maybe_batch?;
                tx_clone.send(batch).await.map_err(|_| {
                    DeltaTableError::Generic(WRITER_TASK_CLOSED_UNEXPECTEDLY_MSG.to_string())
                })?;
            }
            Ok::<(), DeltaTableError>(())
        });
    }

    drop(tx);

    let mut worker_error: Option<DeltaTableError> = None;
    let mut writer_result: Option<DeltaResult<(Vec<Add>, u64, u64)>> = None;
    let mut workers_remaining = worker_count;

    while workers_remaining > 0 || writer_result.is_none() {
        tokio::select! {
            writer_join = &mut writer_handle, if writer_result.is_none() => {
                let result = writer_join
                    .map_err(|e| DeltaTableError::Generic(format!("writer join error: {e}")))
                    .and_then(|join_res| join_res);
                if result.is_err() && workers_remaining > 0 {
                    worker_set.abort_all();
                }
                writer_result = Some(result);
            }
            worker_join = worker_set.join_next(), if workers_remaining > 0 => {
                let Some(worker_join) = worker_join else {
                    workers_remaining = 0;
                    continue;
                };
                workers_remaining -= 1;

                match worker_join {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        let writer_failed = writer_result.as_ref().is_some_and(Result::is_err);
                        if worker_error.is_none()
                            && !(writer_failed && is_writer_task_closed_error(&err))
                        {
                            worker_error = Some(err);
                        }
                        worker_set.abort_all();
                    }
                    Err(join_err) if join_err.is_cancelled() => {
                        let writer_failed = writer_result.as_ref().is_some_and(Result::is_err);
                        if worker_error.is_none() && !writer_failed {
                            worker_error = Some(DeltaTableError::Generic(format!(
                                "worker task unexpectedly cancelled while driving partition: {join_err}"
                            )));
                        }
                    }
                    Err(join_err) => {
                        if worker_error.is_none() {
                            worker_error = Some(DeltaTableError::Generic(format!(
                                "worker join error when driving partition: {join_err}"
                            )));
                        }
                        worker_set.abort_all();
                    }
                }
            }
        }
    }

    while let Some(worker_join) = worker_set.join_next().await {
        match worker_join {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                let writer_failed = writer_result.as_ref().is_some_and(Result::is_err);
                if worker_error.is_none() && !(writer_failed && is_writer_task_closed_error(&err)) {
                    worker_error = Some(err);
                }
            }
            Err(join_err) if join_err.is_cancelled() => {}
            Err(join_err) => {
                if worker_error.is_none() {
                    worker_error = Some(DeltaTableError::Generic(format!(
                        "worker join error when driving partition: {join_err}"
                    )));
                }
            }
        }
    }

    let writer_result = writer_result.ok_or_else(|| {
        DeltaTableError::Generic("writer task did not produce a result".to_string())
    })?;
    let (adds, write_time_ms, rows_written) = match writer_result {
        Ok(values) => values,
        Err(err) => return Err(err),
    };

    if let Some(err) = worker_error {
        return Err(err);
    }

    // Every partition stream funnels into the one `DeltaWriter` task above, so
    // `write_time_ms` is time spent inside a single thread encoding parquet and
    // collecting statistics, however many partitions fed it. That number was
    // being computed and discarded; a run that spends a quarter of its wall
    // clock here with the query engine idle cannot be diagnosed without it.
    tracing::info!(
        target: "deltalake_core::operations::write",
        workers = worker_count,
        rows_written,
        write_time_ms,
        files = adds.len(),
        "delta write streams drained"
    );

    Ok((
        adds,
        WriteStreamMetrics {
            rows_written,
            write_time_ms,
        },
    ))
}

/// Drive every stream with its own [`DeltaWriter`], concurrently.
///
/// A write yields independent files and independent `Add` actions, so there is
/// no reason for the streams to share a writer — and sharing one makes the
/// write serial no matter how wide the plan above it is. Both the partitioned
/// and unpartitioned write paths use this.
///
/// `write_time_ms` in the returned metrics is the **slowest** writer, because
/// the writers run concurrently and that is what the caller waits for. The sum
/// of their times is reported on the log line instead, where the gap between
/// the two shows how much of the available width was actually used.
async fn write_streams_parallel(
    streams: Vec<SendableRecordBatchStream>,
    object_store: ObjectStoreRef,
    config: WriterConfig,
) -> DeltaResult<(Vec<Add>, WriteStreamMetrics)> {
    let stream_count = streams.len();
    let mut join_set = JoinSet::new();
    for mut stream in streams {
        let store = object_store.clone();
        let config = config.clone();
        join_set.spawn(async move {
            let mut writer = DeltaWriter::new(store, config);
            let mut write_ms: u64 = 0;
            let mut rows: u64 = 0;
            while let Some(maybe_batch) = stream.next().await {
                let batch = maybe_batch?;
                rows += batch.num_rows() as u64;
                let wstart = std::time::Instant::now();
                writer.write(&batch).await?;
                write_ms += wstart.elapsed().as_millis() as u64;
            }
            let adds = writer.close().await?;
            Ok::<(Vec<Add>, u64, u64), DeltaTableError>((adds, write_ms, rows))
        });
    }

    let mut all_adds = Vec::new();
    let mut max_write_ms: u64 = 0;
    let mut total_write_ms: u64 = 0;
    let mut total_rows: u64 = 0;
    let mut writers_with_rows: usize = 0;
    while let Some(join_res) = join_set.join_next().await {
        let result = join_res
            .map_err(|e| DeltaTableError::Generic(format!("writer task join error: {e}")))?;
        match result {
            Ok((adds, write_ms, rows)) => {
                all_adds.extend(adds);
                max_write_ms = max_write_ms.max(write_ms);
                total_write_ms += write_ms;
                total_rows += rows;
                if rows > 0 {
                    writers_with_rows += 1;
                }
            }
            Err(e) => {
                join_set.abort_all();
                return Err(e);
            }
        }
    }

    // A stream that received no rows is width that was available and unused.
    // For a partitioned write that is the partition column's cardinality
    // bounding the writers; for an unpartitioned one it should not happen.
    tracing::info!(
        target: "deltalake_core::operations::write",
        streams = stream_count,
        writers_with_rows,
        rows_written = total_rows,
        max_write_ms,
        total_write_ms,
        files = all_adds.len(),
        "delta parallel write drained"
    );

    Ok((
        all_adds,
        WriteStreamMetrics {
            rows_written: total_rows,
            write_time_ms: max_write_ms,
        },
    ))
}

fn is_writer_task_closed_error(err: &DeltaTableError) -> bool {
    matches!(err, DeltaTableError::Generic(msg) if msg == WRITER_TASK_CLOSED_UNEXPECTEDLY_MSG)
}

/// Spreads the plan evenly across writer streams.
///
/// The count is capped by `DELTARS_MAX_CONCURRENT_WRITERS`; a plan that is
/// already a single stream is returned unchanged.
///
/// Renamed from `repartition_by_partition_columns`: it no longer takes the
/// partition columns, because it no longer hashes on them. See the body for
/// why that hash was both unnecessary and the cap on write parallelism.
fn repartition_for_writers(plan: Arc<dyn ExecutionPlan>) -> DeltaResult<Arc<dyn ExecutionPlan>> {
    let original_count = plan.output_partitioning().partition_count();

    if original_count <= 1 {
        return Ok(plan);
    }

    let num_partitions = original_count.min(max_concurrent_writers());

    // Round robin, not a hash on the partition columns.
    //
    // Hashing put every row of one partition value in one stream, so exactly
    // one writer ever touched that value — and the *number of writers* became
    // the cardinality of the partition column. Measured: a table partitioned
    // on `semantic_type`, which takes two values, ran 2 of 20 writers and
    // spent 69.9 s where the work was 138.5 s; one partitioned on `role` ran
    // 3 of 20. Eighteen and seventeen spawned tasks idle.
    //
    // The hash was never needed for correctness. `DeltaWriter` holds a
    // `PartitionWriter` per value and `write` splits each batch with
    // `divide_by_partition_values`, so any writer can be handed any mix of
    // values and still produce correctly partitioned files. What the hash
    // bought was file *count*: one writer per value means one open file per
    // value instead of up to N.
    //
    // Round robin trades that for width — each value may now be written by
    // every stream, so a value's files go from one series to as many as N,
    // each still packed to `target_file_size`. The layout is unchanged, so
    // partition pruning is exactly as it was.
    Ok(Arc::new(RepartitionExec::try_new(
        plan,
        Partitioning::RoundRobinBatch(num_partitions),
    )?))
}

async fn write_data_plan(
    context: Arc<datafusion::execution::TaskContext>,
    plan: Arc<dyn ExecutionPlan>,
    sink_config: WriteSinkConfig,
    partition: Option<usize>,
) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)> {
    let WriteSinkConfig {
        partition_columns,
        object_store,
        target_file_size,
        write_batch_size,
        writer_properties,
        writer_stats_config,
        column_mapping,
        ..
    } = sink_config;
    let (plan, partition_columns, random_prefix_length) =
        apply_column_mapping_to_plan(plan, partition_columns, &column_mapping)?;
    let config = WriterConfig::new(
        plan.schema().clone(),
        partition_columns.clone(),
        writer_properties.clone(),
        target_file_size,
        write_batch_size,
        writer_stats_config.num_indexed_cols,
        writer_stats_config.stats_columns.clone(),
    )
    .with_random_prefix_length(random_prefix_length);

    // An unpartitioned write is written by one writer per input stream, the
    // same way a partitioned one is.
    //
    // It used to funnel every stream through a single mpsc into a single
    // `DeltaWriter`, so the write was serial however many partitions fed it.
    // Measured on a 87.4 M-row table: twenty streams, one writer, 129.9 s —
    // the whole ingest stage, with nineteen cores idle. Nothing required it.
    // A write produces independent files and independent `Add` actions, which
    // is exactly why the partitioned branch below is already allowed to run a
    // writer per stream.
    //
    // The cost is that each writer packs to `target_file_size` independently,
    // so the tail of each stream is a partial file — N partial files instead
    // of one. `write_streams` is kept for the single-stream sink and for the
    // tests that cover its channel's failure propagation.
    if partition_columns.is_empty() {
        // Bounded by `DELTARS_MAX_CONCURRENT_WRITERS` like the partitioned
        // path, because the bound exists to cap writer *memory* and this is
        // the path that holds the most of it.
        //
        // Each `DeltaWriter` buffers toward `target_file_size` plus its
        // in-progress row groups, and none of that registers with DataFusion's
        // memory pool — so the pool's limit does not see it. Taking this path
        // from one writer to one per partition was worth 129.9 s to 8.8 s, but
        // it multiplied that unaccounted buffer by the partition count, and on
        // the full corpus the process reached 124.4 GB of anonymous RSS
        // against a 104 GiB pool limit and was killed. The width is worth
        // having; it needs to be capped.
        let partition_streams = writer_streams(plan, context, partition, true)?;
        let scan_start = std::time::Instant::now();
        let (adds, stream_metrics) =
            write_streams_parallel(partition_streams, object_store, config).await?;

        let scan_time_ms = scan_start
            .elapsed()
            .as_millis()
            .saturating_sub(stream_metrics.write_time_ms as u128) as u64;

        let metrics = WriteExecutionPlanMetrics {
            scan_time_ms,
            write_time_ms: stream_metrics.write_time_ms,
        };

        let actions = adds.into_iter().map(Action::Add).collect::<Vec<_>>();
        return Ok((actions, metrics));
    }

    let partition_streams = writer_streams(plan, context, partition, true)?;
    let scan_start = std::time::Instant::now();

    let (all_adds, stream_metrics) =
        write_streams_parallel(partition_streams, object_store, config).await?;
    let max_write_ms = stream_metrics.write_time_ms;

    let scan_elapsed = scan_start.elapsed().as_millis() as u64;
    let scan_time_ms = scan_elapsed.saturating_sub(max_write_ms);

    let metrics = WriteExecutionPlanMetrics {
        scan_time_ms,
        write_time_ms: max_write_ms,
    };

    let actions = all_adds.into_iter().map(Action::Add).collect::<Vec<_>>();
    Ok((actions, metrics))
}

async fn write_cdc_plan(
    context: Arc<datafusion::execution::TaskContext>,
    plan: Arc<dyn ExecutionPlan>,
    sink_config: WriteSinkConfig,
    partition: Option<usize>,
) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)> {
    let WriteSinkConfig {
        partition_columns,
        object_store,
        target_file_size,
        write_batch_size,
        writer_properties,
        writer_stats_config,
        column_mapping,
        ..
    } = sink_config;
    let (plan, partition_columns, random_prefix_length) =
        apply_column_mapping_to_plan(plan, partition_columns, &column_mapping)?;
    let cdf_store = Arc::new(PrefixStore::new(object_store.clone(), "_change_data"));

    let write_schema = Arc::new(Schema::new(
        plan.schema()
            .clone()
            .fields()
            .into_iter()
            .filter_map(|f| {
                if f.name() != CDC_COLUMN_NAME {
                    Some(f.as_ref().clone())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>(),
    ));
    let cdf_schema = plan.schema().clone();

    let normal_config = WriterConfig::new(
        write_schema.clone(),
        partition_columns.clone(),
        writer_properties.clone(),
        target_file_size,
        write_batch_size,
        writer_stats_config.num_indexed_cols,
        writer_stats_config.stats_columns.clone(),
    )
    .with_random_prefix_length(random_prefix_length);

    let cdf_config = WriterConfig::new(
        cdf_schema.clone(),
        partition_columns.clone(),
        writer_properties.clone(),
        target_file_size,
        write_batch_size,
        writer_stats_config.num_indexed_cols,
        writer_stats_config.stats_columns.clone(),
    )
    .with_random_prefix_length(random_prefix_length);

    // Keep the previous single-writer fan-in path for unpartitioned tables.
    if partition_columns.is_empty() {
        let (tx_normal, mut rx_normal) = mpsc::channel::<RecordBatch>(channel_size());
        let (tx_cdf, mut rx_cdf) = mpsc::channel::<RecordBatch>(channel_size());

        let normal_writer_handle = tokio::task::spawn(async move {
            let mut writer = DeltaWriter::new(object_store, normal_config);
            let mut total_write_ms: u64 = 0;
            while let Some(batch) = rx_normal.recv().await {
                let wstart = std::time::Instant::now();
                writer.write(&batch).await?;
                total_write_ms += wstart.elapsed().as_millis() as u64;
            }
            let adds = writer.close().await?;
            Ok::<(Vec<Add>, u64), DeltaTableError>((adds, total_write_ms))
        });

        let cdf_writer_handle = tokio::task::spawn(async move {
            let mut writer = DeltaWriter::new(cdf_store, cdf_config);
            let mut total_write_ms: u64 = 0;
            while let Some(batch) = rx_cdf.recv().await {
                let wstart = std::time::Instant::now();
                writer.write(&batch).await?;
                total_write_ms += wstart.elapsed().as_millis() as u64;
            }
            let adds = writer.close().await?;
            Ok::<(Vec<Add>, u64), DeltaTableError>((adds, total_write_ms))
        });

        let partition_streams = writer_streams(plan, context, partition, false)?;
        let mut worker_handles = Vec::with_capacity(partition_streams.len());
        let scan_start = std::time::Instant::now();

        for mut partition_stream in partition_streams {
            let txn = tx_normal.clone();
            let txc = tx_cdf.clone();
            let session_ctx = SessionContext::new();

            let h = tokio::task::spawn(async move {
                while let Some(maybe_batch) = partition_stream.next().await {
                    let batch = maybe_batch?;

                    // split batch since upstream unioned write and cdf plans
                    let table_provider: Arc<dyn TableProvider> = Arc::new(MemTable::try_new(
                        batch.schema(),
                        vec![vec![batch.clone()]],
                    )?);
                    let batch_df = session_ctx
                        .read_table(table_provider)
                        .map_err(|e| DeltaTableError::Generic(format!("read_table failed: {e}")))?;

                    let normal_df = batch_df.clone().filter(col(CDC_COLUMN_NAME).in_list(
                        vec![lit("delete"), lit("source_delete"), lit("update_preimage")],
                        true,
                    ))?;

                    let cdf_df = batch_df.filter(col(CDC_COLUMN_NAME).in_list(
                        vec![
                            lit("delete"),
                            lit("insert"),
                            lit("update_preimage"),
                            lit("update_postimage"),
                        ],
                        false,
                    ))?;

                    let mut normal_stream = normal_df.execute_stream().await?;
                    while let Some(mut normal_batch) = normal_stream.try_next().await? {
                        let mut idx: Option<usize> = None;
                        for (i_field, field) in
                            normal_batch.schema_ref().fields().iter().enumerate()
                        {
                            if field.name() == CDC_COLUMN_NAME {
                                idx = Some(i_field);
                                break;
                            }
                        }
                        normal_batch.remove_column(idx.ok_or(DeltaTableError::generic(
                            "idx of _change_type col not found. This shouldn't have happened.",
                        ))?);

                        txn.send(normal_batch).await.map_err(|_| {
                            DeltaTableError::Generic(
                                "normal writer closed unexpectedly".to_string(),
                            )
                        })?;
                    }

                    let mut cdf_stream = cdf_df.execute_stream().await?;
                    while let Some(cdf_batch) = cdf_stream.try_next().await? {
                        txc.send(cdf_batch).await.map_err(|_| {
                            DeltaTableError::Generic("cdf writer closed unexpectedly".to_string())
                        })?;
                    }
                }
                Ok::<(), DeltaTableError>(())
            });

            worker_handles.push(h);
        }

        drop(tx_normal);
        drop(tx_cdf);

        let normal_join = normal_writer_handle
            .await
            .map_err(|e| DeltaTableError::Generic(format!("normal writer join error: {e}")))?;
        let (normal_adds, normal_write_ms) = match normal_join {
            Ok(ok) => ok,
            Err(e) => {
                cdf_writer_handle.abort();
                for handle in &worker_handles {
                    handle.abort();
                }
                for handle in worker_handles {
                    let _ = handle.await;
                }
                return Err(e);
            }
        };

        let cdf_join = cdf_writer_handle
            .await
            .map_err(|e| DeltaTableError::Generic(format!("cdf writer join error: {e}")))?;
        let (cdf_adds, cdf_write_ms) = match cdf_join {
            Ok(ok) => ok,
            Err(e) => {
                for handle in &worker_handles {
                    handle.abort();
                }
                for handle in worker_handles {
                    let _ = handle.await;
                }
                return Err(e);
            }
        };

        for h in worker_handles {
            let join_res = h.await.map_err(|e| {
                DeltaTableError::Generic(format!("worker join error when driving partition: {e}"))
            })?;
            join_res?;
        }

        let mut actions = normal_adds.into_iter().map(Action::Add).collect::<Vec<_>>();
        let mut cdf_actions = cdf_adds
            .into_iter()
            .map(|add| {
                Action::Cdc(AddCDCFile {
                    path: format!("_change_data/{}", add.path),
                    size: add.size,
                    partition_values: add.partition_values,
                    data_change: false,
                    tags: add.tags,
                })
            })
            .collect::<Vec<_>>();
        actions.append(&mut cdf_actions);

        let write_time_ms = normal_write_ms + cdf_write_ms;
        let scan_elapsed = scan_start.elapsed().as_millis() as u64;
        let scan_time_ms = scan_elapsed.saturating_sub(write_time_ms);

        let metrics = WriteExecutionPlanMetrics {
            scan_time_ms,
            write_time_ms,
        };

        return Ok((actions, metrics));
    }

    let partition_streams = writer_streams(plan, context, partition, true)?;
    let scan_start = std::time::Instant::now();
    let mut join_set = JoinSet::new();

    for mut stream in partition_streams {
        let store = object_store.clone();
        let cdf_store: ObjectStoreRef = cdf_store.clone();
        let normal_config = normal_config.clone();
        let cdf_config = cdf_config.clone();

        join_set.spawn(async move {
            let mut normal_writer = DeltaWriter::new(store, normal_config);
            let mut cdf_writer = DeltaWriter::new(cdf_store, cdf_config);
            let session_ctx = SessionContext::new();
            let mut write_ms: u64 = 0;

            while let Some(maybe_batch) = stream.next().await {
                let batch = maybe_batch?;

                // split batch since upstream unioned write and cdf plans
                let table_provider: Arc<dyn TableProvider> = Arc::new(MemTable::try_new(
                    batch.schema(),
                    vec![vec![batch.clone()]],
                )?);
                let batch_df = session_ctx
                    .read_table(table_provider)
                    .map_err(|e| DeltaTableError::Generic(format!("read_table failed: {e}")))?;

                let normal_df = batch_df.clone().filter(col(CDC_COLUMN_NAME).in_list(
                    vec![lit("delete"), lit("source_delete"), lit("update_preimage")],
                    true,
                ))?;

                let cdf_df = batch_df.filter(col(CDC_COLUMN_NAME).in_list(
                    vec![
                        lit("delete"),
                        lit("insert"),
                        lit("update_preimage"),
                        lit("update_postimage"),
                    ],
                    false,
                ))?;

                let mut normal_stream = normal_df.execute_stream().await?;
                while let Some(mut normal_batch) = normal_stream.try_next().await? {
                    let mut idx: Option<usize> = None;
                    for (i_field, field) in normal_batch.schema_ref().fields().iter().enumerate() {
                        if field.name() == CDC_COLUMN_NAME {
                            idx = Some(i_field);
                            break;
                        }
                    }
                    normal_batch.remove_column(idx.ok_or(DeltaTableError::generic(
                        "idx of _change_type col not found. This shouldn't have happened.",
                    ))?);

                    let wstart = std::time::Instant::now();
                    normal_writer.write(&normal_batch).await?;
                    write_ms += wstart.elapsed().as_millis() as u64;
                }

                let mut cdf_stream = cdf_df.execute_stream().await?;
                while let Some(cdf_batch) = cdf_stream.try_next().await? {
                    let wstart = std::time::Instant::now();
                    cdf_writer.write(&cdf_batch).await?;
                    write_ms += wstart.elapsed().as_millis() as u64;
                }
            }

            let normal_adds = normal_writer.close().await?;
            let cdf_adds = cdf_writer.close().await?;
            Ok::<(Vec<Add>, Vec<Add>, u64), DeltaTableError>((normal_adds, cdf_adds, write_ms))
        });
    }

    let mut all_actions = Vec::new();
    // Writers run in parallel, so wall-clock write time is the slowest task
    let mut max_write_ms: u64 = 0;
    while let Some(join_res) = join_set.join_next().await {
        let result = join_res
            .map_err(|e| DeltaTableError::Generic(format!("writer task join error: {e}")))?;
        match result {
            Ok((normal_adds, cdf_adds, write_ms)) => {
                all_actions.extend(normal_adds.into_iter().map(Action::Add));
                all_actions.extend(cdf_adds.into_iter().map(|add| {
                    Action::Cdc(AddCDCFile {
                        path: format!("_change_data/{}", add.path),
                        size: add.size,
                        partition_values: add.partition_values,
                        data_change: false,
                        tags: add.tags,
                    })
                }));
                max_write_ms = max_write_ms.max(write_ms);
            }
            Err(e) => {
                join_set.abort_all();
                return Err(e);
            }
        }
    }

    let scan_elapsed = scan_start.elapsed().as_millis() as u64;
    let scan_time_ms = scan_elapsed.saturating_sub(max_write_ms);

    let metrics = WriteExecutionPlanMetrics {
        scan_time_ms,
        write_time_ms: max_write_ms,
    };

    Ok((all_actions, metrics))
}
