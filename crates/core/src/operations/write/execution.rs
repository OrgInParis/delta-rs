use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};

use arrow::datatypes::Schema;
use arrow_array::RecordBatch;
use datafusion::catalog::Session;
use datafusion::common::ToDFSchema;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, col, lit, when};
use datafusion::physical_expr::expressions::col as physical_col;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, Partitioning, SendableRecordBatchStream,
    execute_stream, execute_stream_partitioned,
};
use delta_kernel::table_configuration::TableConfiguration;
use futures::StreamExt as _;
use object_store::path::Path;
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use url::Url;

use crate::DeltaTableError;
use crate::datafile::DeltaWriterProperties;
use crate::datafile::writer::{DeltaWriter, UploadBudget, WriterConfig, write_batches_timed};
use crate::delta_datafusion::{
    ColumnMappingState, DataValidationExec, ValidationCheck, validation_predicates,
};
use crate::errors::DeltaResult;
use crate::kernel::{Action, Add, AddCDCFile};
use crate::logstore::{LogStore, ObjectStoreRef};
use crate::operations::cdc::CDC_COLUMN_NAME;
use crate::operations::write::lanes::{LaneLimits, WriterLanes};

/// Error message used when a worker's `send` fails because the writer task has
/// already closed the channel (e.g. the writer errored). It is recognised by
/// [`is_writer_task_closed_error`] so the real (writer) error is surfaced
/// instead of this downstream symptom.
const WRITER_TASK_CLOSED_UNEXPECTEDLY_MSG: &str = "Writer task closed unexpectedly";

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::num::NonZeroU64;
    use std::pin::Pin;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    };
    use std::task::{Context, Poll};
    use std::time::{Duration, Instant};

    use arrow_array::cast::AsArray as _;
    use arrow_array::types::Int64Type;
    use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use datafusion::catalog::memory::MemorySourceConfig;
    use datafusion::common::Result as DataFusionResult;
    use datafusion::error::DataFusionError;
    use datafusion::physical_plan::{RecordBatchStream, stream::RecordBatchStreamAdapter};
    use datafusion::prelude::SessionContext;
    use futures::{Stream, TryStreamExt as _, stream};
    use object_store::memory::InMemory;
    use parquet::column::page_store::{
        InMemoryPageStore, PageKey, PageStore, PageStoreArgs, PageStoreFactory,
    };
    use parquet::errors::Result as ParquetResult;
    use parquet::file::properties::WriterProperties;
    use rstest::rstest;
    use url::Url;

    use crate::datafile::writer::ArrowWriterOptions;
    use crate::datafile::writer::test_utils::test_props;

    use super::{
        CDC_COLUMN_NAME, LaneLimits, ObjectStoreRef, SendableRecordBatchStream, WriteSinkConfig,
        WriterConfig, WriterLanes, max_concurrent_writers, parse_positive_usize, queued_batches,
        write_lanes, write_partitions, write_streams, writer_batch_concurrency, writer_lanes,
    };

    #[rstest]
    #[case::zero(Some("0"), 7)]
    #[case::negative(Some("-1"), 7)]
    #[case::unparsable(Some("1GB"), 7)]
    #[case::empty(Some(""), 7)]
    #[case::missing(None, 7)]
    #[case::positive(Some("8"), 8)]
    fn parse_positive_usize_falls_back_only_on_a_non_positive_value(
        #[case] raw: Option<&str>,
        #[case] expected: usize,
    ) {
        assert_eq!(parse_positive_usize(raw, 7), expected);
    }

    #[test]
    fn all_inputs_together_hold_the_batches_of_one_budget() {
        let budget = writer_batch_concurrency();
        assert_eq!(queued_batches(1), budget);
        for inputs in 1..=budget {
            let queued = queued_batches(inputs);
            assert!(queued * inputs <= budget && (queued + 1) * inputs > budget);
        }
    }

    /// Two partitions of a plan each have the same eight values.
    #[rstest]
    #[case::values_of_a_partitioned_table(&["id"], None, 2)]
    #[case::table_without_partition_columns(&[], None, 1)]
    #[case::partition_of_this_process(&["id"], Some(1), 1)]
    #[tokio::test]
    async fn each_value_of_the_partition_columns_goes_to_one_input(
        #[case] partition_columns: &[&str],
        #[case] partition: Option<usize>,
        #[case] inputs: usize,
    ) {
        let ids = Arc::new(Int64Array::from_iter_values(0..8)) as _;
        let rows = RecordBatch::try_from_iter([("id", ids)]).unwrap();
        let partitions = [vec![rows.clone()], vec![rows.clone()]];
        let plan = MemorySourceConfig::try_new_exec(&partitions, rows.schema(), None).unwrap();
        let partition_columns: Vec<_> = partition_columns.iter().map(ToString::to_string).collect();
        let context = SessionContext::new().task_ctx();

        let mut lanes = writer_lanes(context, plan, partition, &partition_columns, None).unwrap();

        assert_eq!(lanes.input_count(), inputs.min(max_concurrent_writers()));
        let mut found = Vec::new();
        while let Some(lane) = lanes.next().await.unwrap() {
            let batches: Vec<RecordBatch> = lane.try_collect().await.unwrap();
            let ids = batches.iter().flat_map(|batch| {
                let ids = batch.column(0).as_primitive::<Int64Type>();
                ids.values().to_vec()
            });
            let ids: BTreeSet<_> = ids.collect();
            found.extend(ids);
        }
        found.sort_unstable();
        assert_eq!(found, (0..8).collect::<Vec<_>>());
    }

    /// Two writers at the same time, with their time in `write` and that of their column tasks.
    #[rstest]
    #[case::column_tasks_take_longer([(5, 90), (7, 3)], 90, 7)]
    #[case::write_takes_longer([(5, 9), (30, 3)], 30, 30)]
    #[tokio::test]
    async fn the_slowest_writer_gives_the_time_of_the_write(
        #[case] times: [(u64, u64); 2],
        #[case] write_time_ms: u64,
        #[case] longest_write_ms: u64,
    ) {
        let schema = write_streams_schema();
        let input = || -> SendableRecordBatchStream {
            let batches = stream::iter([Ok(RecordBatch::new_empty(schema.clone()))]);
            Box::pin(RecordBatchStreamAdapter::new(schema.clone(), batches))
        };
        let limits = LaneLimits {
            lanes: 2,
            bytes_per_lane: None,
            queued_batches: 1,
        };
        let lanes = WriterLanes::new(vec![input(), input()], limits);
        let times = Mutex::new(times.into_iter());
        let start = Instant::now();

        let (_, metrics) = write_lanes(lanes, |_| {
            let (write_ms, encoding_ms) = times.lock().unwrap().next().unwrap();
            async move {
                tokio::time::sleep(Duration::from_millis(100)).await;
                Ok((vec![], write_ms, encoding_ms))
            }
        })
        .await
        .unwrap();

        let elapsed_ms = start.elapsed().as_millis() as u64;
        assert_eq!(metrics.write_time_ms, write_time_ms);
        let scan_times = 100 - longest_write_ms..=elapsed_ms - longest_write_ms;
        assert!(scan_times.contains(&metrics.scan_time_ms), "{metrics:?}");
    }

    /// Page stores that take 10 ms for each value, so that the encoding of the columns has a
    /// known minimum time.
    #[derive(Debug, Default)]
    struct SlowPageStores {
        delays_ms: Arc<AtomicU64>,
    }

    impl PageStoreFactory for SlowPageStores {
        fn create(&self, _: &PageStoreArgs<'_>) -> ParquetResult<Box<dyn PageStore>> {
            Ok(Box::new(SlowPageStore {
                delays_ms: self.delays_ms.clone(),
                store: InMemoryPageStore::default(),
            }))
        }
    }

    struct SlowPageStore {
        delays_ms: Arc<AtomicU64>,
        store: InMemoryPageStore,
    }

    impl PageStore for SlowPageStore {
        fn put(&mut self, value: bytes::Bytes) -> ParquetResult<PageKey> {
            std::thread::sleep(Duration::from_millis(10));
            self.delays_ms.fetch_add(10, Ordering::Relaxed);
            self.store.put(value)
        }

        fn take(&mut self, key: PageKey) -> ParquetResult<bytes::Bytes> {
            self.store.take(key)
        }
    }

    /// Each column has three pages: two are full while its rows arrive, the last one ends with
    /// the file.
    #[rstest]
    #[case::data(&[], false)]
    #[case::data_of_a_partitioned_table(&["id"], false)]
    #[case::change_data(&[], true)]
    #[case::change_data_of_a_partitioned_table(&["id"], true)]
    #[tokio::test]
    async fn the_time_of_a_write_contains_the_encoding_of_its_columns(
        #[case] partition_columns: &[&str],
        #[case] contains_cdc: bool,
        #[values(true, false)] parallel: bool,
    ) {
        let mut rows: Vec<(&str, ArrayRef)> = vec![
            ("id", Arc::new(Int64Array::from(vec![1; 250]))),
            ("value", Arc::new(Int64Array::from_iter_values(0..250))),
        ];
        if contains_cdc {
            let change_types = Arc::new(StringArray::from(vec!["insert"; 250]));
            rows.push((CDC_COLUMN_NAME, change_types));
        }
        let rows = RecordBatch::try_from_iter(rows).unwrap();
        let schema = rows.schema();
        let plan = MemorySourceConfig::try_new_exec(&[vec![rows]], schema, None).unwrap();
        let page_stores = SlowPageStores::default();
        let delays_ms = page_stores.delays_ms.clone();
        let parquet = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_data_page_row_count_limit(100)
            .set_write_batch_size(100)
            .build();
        let arrow = ArrowWriterOptions::new()
            .with_page_store_factory(Arc::new(page_stores))
            .with_enable_parallel_encoding(parallel);
        let config = WriteSinkConfig {
            partition_columns: partition_columns.iter().map(ToString::to_string).collect(),
            object_store: write_streams_object_store(),
            store_root: Url::parse("memory:///").unwrap(),
            props: test_props(Some(parquet), Some(arrow), None, None),
            column_mapping: None,
        };
        let context = SessionContext::new().task_ctx();
        let start = Instant::now();

        let (_, metrics) = write_partitions(context, plan, None, config, contains_cdc)
            .await
            .unwrap();

        let elapsed_ms = start.elapsed().as_millis() as u64;
        let encoding_ms = delays_ms.load(Ordering::Relaxed);
        assert!(encoding_ms > 0);
        let (scan_ms, write_ms) = (metrics.scan_time_ms, metrics.write_time_ms);
        // This runtime has one thread, so the column tasks run one after another.
        assert!(write_ms <= elapsed_ms, "{metrics:?}");
        if parallel {
            // None of them runs while `DeltaWriter::write` does.
            assert!(write_ms >= encoding_ms, "{metrics:?}");
            assert!(scan_ms >= encoding_ms, "{metrics:?}");
        } else {
            // `DeltaWriter::write` encodes all pages except the last one of each column.
            assert!(write_ms > 0, "{metrics:?}");
            assert!(scan_ms + write_ms >= encoding_ms, "{metrics:?}");
        }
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
            test_props(None, None, Some(NonZeroU64::new(1024).unwrap()), Some(1024)),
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
    async fn test_write_streams_empty_is_noop() {
        // No input streams: must return an empty result (no producers spawned).
        let config = write_streams_config(write_streams_schema());
        let (adds, metrics) = write_streams(vec![], write_streams_object_store(), config)
            .await
            .unwrap();
        assert!(adds.is_empty());
        assert_eq!(metrics.rows_written, 0);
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

const DEFAULT_WRITER_BATCH_CHANNEL_SIZE: usize = 10;

/// Try parse a positive `usize` knob, falling back to `default`
fn parse_positive_usize(raw: Option<&str>, default: usize) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

/// How many record batches may be in flight on a write path. It bounds the
/// producer→writer channel capacity in `write_streams` (and the change-data
/// fan-in). Tunable via `DELTARS_WRITER_BATCH_CHANNEL_SIZE` (default 10); read once.
fn writer_batch_concurrency() -> usize {
    static CONCURRENCY: OnceLock<usize> = OnceLock::new();
    *CONCURRENCY.get_or_init(|| {
        parse_positive_usize(
            std::env::var("DELTARS_WRITER_BATCH_CHANNEL_SIZE")
                .ok()
                .as_deref(),
            DEFAULT_WRITER_BATCH_CHANNEL_SIZE,
        )
    })
}

/// Cap on concurrent writer tasks. Each writer holds open multipart uploads
/// and in-memory buffers, so more writers means higher memory and FD usage.
/// Defaults to `available_parallelism` (matching DataFusion's `target_partitions`),
/// clamped to [1, 128]. Override via `DELTARS_MAX_CONCURRENT_WRITERS`.
/// Distinct from `DELTARS_WRITER_BATCH_CHANNEL_SIZE` (channel backpressure) and
/// `DELTARS_MAX_CONCURRENCY_TASKS` in `datafile::writer` (per-file multipart upload
/// parallelism).
fn max_concurrent_writers() -> usize {
    static MAX_WRITERS: OnceLock<usize> = OnceLock::new();
    *MAX_WRITERS.get_or_init(|| {
        std::env::var("DELTARS_MAX_CONCURRENT_WRITERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
            })
            .clamp(1, 128)
    })
}

/// Metrics captured from execution
#[derive(Debug, Default, Clone)]
pub struct WriteExecutionPlanMetrics {
    /// Elapsed time without the time that the slowest writer, which runs at the same time,
    /// took to accept the batches.
    pub scan_time_ms: u64,
    /// Time of the slowest writer. The tasks that encode its columns run at the same time
    /// and their times are added up, so this can be longer than the elapsed time.
    pub write_time_ms: u64,
}

/// Directory under the table root for change data files.
const CHANGE_DATA_DIR: &str = "_change_data";

/// Where and how one write produces its files, after planning and validation.
#[derive(Clone)]
pub struct WriteSinkConfig {
    pub(super) partition_columns: Vec<String>,
    pub(super) object_store: ObjectStoreRef,
    /// The root of `object_store`. Another process finds its own store by this URL, which
    /// carries no credentials and grants no access.
    pub(super) store_root: Url,
    /// How the files are encoded, with the table's stats config and format options filled in.
    pub(super) props: DeltaWriterProperties,
    pub(super) column_mapping: Option<ColumnMappingState>,
}

impl std::fmt::Debug for WriteSinkConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WriteSinkConfig")
            .field("partition_columns", &self.partition_columns)
            .field("store_root", &self.store_root.as_str())
            .field("target_file_size", &self.props.target_file_size())
            .field("column_mapping", &self.column_mapping.is_some())
            .finish_non_exhaustive()
    }
}

impl WriteSinkConfig {
    fn try_new(
        table_config: &TableConfiguration,
        log_store: &dyn LogStore,
        props: DeltaWriterProperties,
    ) -> DeltaResult<Self> {
        Ok(Self {
            partition_columns: table_config.metadata().partition_columns().to_vec(),
            object_store: log_store.object_store(),
            store_root: log_store.write_root_url(),
            props: props
                .apply_table_stats(table_config)
                .apply_table_format(table_config)?,
            column_mapping: ColumnMappingState::from_table_config(table_config),
        })
    }
}

/// Produces the files of a write in place of this process. An operation calls it after it has
/// added its validation to the plan and before it builds its commit.
///
/// An implementation must return the file actions of accepted work only, and it must bring the
/// observations of the plan's operators back into `plan`
/// ([`WriteObservations`](crate::delta_datafusion::write_observations::WriteObservations)),
/// because the operation reads its metrics there.
#[async_trait::async_trait]
pub trait WriteExecutor: std::fmt::Debug + Send + Sync {
    /// Write the rows of `plan` and return the actions for the files.
    async fn execute(
        &self,
        session: &dyn Session,
        plan: Arc<dyn ExecutionPlan>,
        config: WriteSinkConfig,
        contains_cdc: bool,
    ) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)>;
}

/// The session extension that installs a [`WriteExecutor`].
#[derive(Debug, Clone)]
pub struct WriteExecution(pub Arc<dyn WriteExecutor>);

/// Write with the session's [`WriteExecutor`], or in this process if it has none.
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

/// Write all partitions of an already validated plan in this process, whether or not the
/// session has a [`WriteExecutor`].
pub async fn execute_write_locally(
    session: &dyn Session,
    plan: Arc<dyn ExecutionPlan>,
    config: WriteSinkConfig,
    contains_cdc: bool,
) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)> {
    write_partitions(session.task_ctx(), plan, None, config, contains_cdc).await
}

/// Write `partition` of an already validated plan, or all partitions if it is `None`.
pub(super) async fn write_partitions(
    context: Arc<TaskContext>,
    plan: Arc<dyn ExecutionPlan>,
    partition: Option<usize>,
    config: WriteSinkConfig,
    contains_cdc: bool,
) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)> {
    if contains_cdc {
        write_cdc_plan(context, plan, partition, config).await
    } else {
        write_data_plan(context, plan, partition, config).await
    }
}

/// `plan` under the table's constraint and invariant checks plus the rewrite
/// `predicate`, with the internal insert-marker column dropped.
fn validated_plan(
    table_config: &TableConfiguration,
    session: &dyn Session,
    plan: Arc<dyn ExecutionPlan>,
    predicate: Option<Expr>,
    contains_cdc: bool,
    insert_marker_column: Option<&str>,
) -> DeltaResult<Arc<dyn ExecutionPlan>> {
    let mut validations =
        validation_predicates(session, &plan.schema().to_dfschema()?, table_config)?;

    if let Some(mut pred) = predicate {
        // DataRescue uses an internal insert-marker column; CDC-only plans rely on `_change_type`.
        // A rewrite plan never needs both paths at once.
        if let Some(insert_marker_column) = insert_marker_column {
            pred = when(col(insert_marker_column).eq(lit(true)), pred).otherwise(lit(true))?;
        } else if contains_cdc {
            pred = when(col(CDC_COLUMN_NAME).eq(lit("insert")), pred).otherwise(lit(true))?;
        }
        validations.push(ValidationCheck::new(pred, "write predicate"));
    }

    let plan = DataValidationExec::try_new_with_labeled_predicates(session, plan, validations)?;
    match insert_marker_column {
        Some(insert_marker_column) => drop_internal_column(plan, insert_marker_column),
        None => Ok(plan),
    }
}

/// The change data action for `add`, whose path is already table-relative.
fn add_cdc_file(add: Add) -> Action {
    Action::Cdc(AddCDCFile {
        path: add.path,
        size: add.size,
        partition_values: add.partition_values,
        data_change: false,
        tags: add.tags,
    })
}

/// A plan with its (physical) partition columns and optional random-prefix length.
type ColumnMappedPlan = (Arc<dyn ExecutionPlan>, Vec<String>, Option<usize>);

/// Apply column mapping to a write plan: wrap it so its batches are emitted physically, translate
/// partition columns to physical names, and request a random file prefix. No-op (returns its
/// inputs) when `column_mapping` is `None`.
fn apply_column_mapping_to_plan(
    plan: Arc<dyn ExecutionPlan>,
    partition_columns: Vec<String>,
    column_mapping: &Option<ColumnMappingState>,
) -> DeltaResult<ColumnMappedPlan> {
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
    /// Time of the column tasks, see [`DeltaWriter::close_timed`].
    pub encoding_time_ms: u64,
}

/// Time of a writer that spent `write_ms` in [`DeltaWriter::write`] and whose column tasks
/// encoded for `encoding_ms`. `write` waits for tasks that are behind, so the two overlap and
/// only the longer one counts.
fn writer_time_ms(write_ms: u64, encoding_ms: u64) -> u64 {
    write_ms.max(encoding_ms)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn write_execution_plan_v2(
    table_config: &TableConfiguration,
    session: &dyn Session,
    plan: Arc<dyn ExecutionPlan>,
    log_store: &dyn LogStore,
    props: DeltaWriterProperties,
    predicate: Option<Expr>,
    contains_cdc: bool,
    insert_marker_column: Option<String>,
) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)> {
    let plan = validated_plan(
        table_config,
        session,
        plan,
        predicate,
        contains_cdc,
        insert_marker_column.as_deref(),
    )?;
    let sink_config = WriteSinkConfig::try_new(table_config, log_store, props)?;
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
    write_as_cdc: bool,
    props: DeltaWriterProperties,
) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)> {
    let sink_config = WriteSinkConfig::try_new(table_config, log_store, props)?;
    execute_write(session, exec, sink_config, write_as_cdc).await
}

fn is_writer_task_closed_error(err: &DeltaTableError) -> bool {
    matches!(err, DeltaTableError::Generic(msg) if msg == WRITER_TASK_CLOSED_UNEXPECTEDLY_MSG)
}

/// Synthetic error the writer task returns when it aborted because the write was
/// cancelled (a worker failed, or the whole `write_streams` future was dropped).
/// Recognized so the original failure is surfaced instead of this symptom.
const WRITE_CANCELLED_MSG: &str = "write cancelled before completion";

fn is_write_cancelled_error(err: &DeltaTableError) -> bool {
    matches!(err, DeltaTableError::Generic(msg) if msg == WRITE_CANCELLED_MSG)
}

/// Sets the shared cancellation flag when dropped while armed. Held by the
/// `write_streams` future so that dropping it (e.g. a sibling partition's
/// failure aborting this task) poisons the detached writer task, which then
/// aborts its uploads at channel EOF instead of finalizing orphan files.
struct CancelOnDrop {
    flag: Arc<AtomicBool>,
    armed: bool,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, AtomicOrdering::Release);
        }
    }
}

/// Drain one or more streams through a single [`DeltaWriter`].
///
/// One worker task is spawned per input stream (so the per-stream scan/compute in
/// `next()` parallelizes across runtime threads); all workers feed the writer task
/// over a bounded channel (capacity `writer_batch_concurrency()`), overlapping
/// scan/compute with parquet encode+upload under backpressure. On any stream or
/// writer error the remaining workers are aborted, the writer aborts its uploads,
/// and the underlying error is surfaced.
pub(crate) async fn write_streams(
    streams: Vec<SendableRecordBatchStream>,
    object_store: ObjectStoreRef,
    config: WriterConfig,
) -> DeltaResult<(Vec<Add>, WriteStreamMetrics)> {
    write_streams_with_capacity(streams, object_store, config, writer_batch_concurrency()).await
}

/// [`write_streams`] with an explicit producer→writer channel capacity, so a
/// caller running many single-stream drains concurrently (the partitioned write
/// path) can split one global batch budget across them instead of multiplying it.
pub(crate) async fn write_streams_with_capacity(
    streams: Vec<SendableRecordBatchStream>,
    object_store: ObjectStoreRef,
    config: WriterConfig,
    channel_capacity: usize,
) -> DeltaResult<(Vec<Add>, WriteStreamMetrics)> {
    let worker_count = streams.len();
    let (tx, rx) = mpsc::channel::<RecordBatch>(channel_capacity.max(1));

    let cancelled = Arc::new(AtomicBool::new(false));
    let mut cancel_guard = CancelOnDrop {
        flag: cancelled.clone(),
        armed: true,
    };

    let writer_cancelled = cancelled.clone();
    let mut writer_handle = tokio::task::spawn(async move {
        let mut writer = DeltaWriter::new(object_store, config);
        // Drain the channel through the shared timed-write loop
        // (datafile::writer::write_batches_timed) — the same loop the basic
        // DeltaDataWriter::write_all uses, so timing/row accounting lives in one place.
        let batches = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv()
                .await
                .map(|batch| (Ok::<_, DeltaTableError>(batch), rx))
        })
        .boxed();
        let metrics = match write_batches_timed(&mut writer, batches).await {
            Ok(metrics) => metrics,
            Err(e) => {
                // Abort rather than drop: dropping leaks the open multipart uploads.
                let _ = writer.abort().await;
                return Err(e);
            }
        };
        // Channel EOF also happens when the producers were torn down by a
        // cancellation (worker failure, or this drain's future being dropped by
        // an aborted sibling task). Abort the partial data instead of
        // finalizing orphan files for a write that already failed.
        if writer_cancelled.load(AtomicOrdering::Acquire) {
            let _ = writer.abort().await;
            return Err(DeltaTableError::Generic(WRITE_CANCELLED_MSG.to_string()));
        }
        let (adds, encoding_time_ms) = writer.close_timed().await?;
        let metrics = WriteStreamMetrics {
            rows_written: metrics.rows_written,
            write_time_ms: metrics.write_time_ms,
            encoding_time_ms,
        };
        Ok::<_, DeltaTableError>((adds, metrics))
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
    let mut writer_result: Option<DeltaResult<(Vec<Add>, WriteStreamMetrics)>> = None;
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
                        // Poison the writer before tearing the producers down, so
                        // it aborts at channel EOF instead of closing partial data.
                        cancelled.store(true, AtomicOrdering::Release);
                        worker_set.abort_all();
                    }
                    Err(join_err) if join_err.is_cancelled() => {
                        let writer_failed = writer_result.as_ref().is_some_and(Result::is_err);
                        if worker_error.is_none() && !writer_failed {
                            worker_error = Some(DeltaTableError::Generic(format!(
                                "worker task unexpectedly cancelled while driving partition: {join_err}"
                            )));
                            cancelled.store(true, AtomicOrdering::Release);
                        }
                    }
                    Err(join_err) => {
                        if worker_error.is_none() {
                            worker_error = Some(DeltaTableError::Generic(format!(
                                "worker join error when driving partition: {join_err}"
                            )));
                        }
                        cancelled.store(true, AtomicOrdering::Release);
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

    // The writer task has finished — there is nothing left for the drop guard to
    // poison, and disarming it keeps an already-successful close from being
    // misread as cancelled by a later drain in this task.
    cancel_guard.armed = false;

    let writer_result = writer_result.ok_or_else(|| {
        DeltaTableError::Generic("writer task did not produce a result".to_string())
    })?;
    let written = match writer_result {
        Ok(written) => written,
        // The synthetic cancellation error means a worker failure triggered the
        // abort; surface the original failure instead of the symptom.
        Err(err) if is_write_cancelled_error(&err) && worker_error.is_some() => {
            return Err(worker_error.expect("checked is_some"));
        }
        Err(err) => return Err(err),
    };

    if let Some(err) = worker_error {
        return Err(err);
    }

    Ok(written)
}

/// The lanes for the rows of `plan`: the single `partition` that this process was given, or all.
///
/// Rows of a partitioned table are hashed by its partition columns first, so that each value goes to
/// one input. A value then gets a file from more than one writer only if the table has too few values
/// to keep all writers busy.
fn writer_lanes(
    context: Arc<TaskContext>,
    plan: Arc<dyn ExecutionPlan>,
    partition: Option<usize>,
    partition_columns: &[String],
    target_file_size: Option<NonZeroU64>,
) -> DeltaResult<WriterLanes> {
    let lanes = match partition {
        Some(_) => 1,
        None => plan
            .output_partitioning()
            .partition_count()
            .min(max_concurrent_writers()),
    };
    let inputs = match partition {
        Some(partition) => vec![plan.execute(partition, context)?],
        None if lanes > 1 && !partition_columns.is_empty() => {
            let schema = plan.schema();
            let values = partition_columns
                .iter()
                .map(|name| physical_col(name, &schema))
                .collect::<Result<Vec<_>, _>>()?;
            let plan = RepartitionExec::try_new(plan, Partitioning::Hash(values, lanes))?;
            execute_stream_partitioned(Arc::new(plan), context)?
        }
        None => vec![execute_stream(plan, context)?],
    };
    let limits = LaneLimits {
        lanes,
        bytes_per_lane: target_file_size
            .map(|size| usize::try_from(size.get()).unwrap_or(usize::MAX)),
        queued_batches: queued_batches(inputs.len()),
    };
    Ok(WriterLanes::new(inputs, limits))
}

/// The batches that wait for the writers of one input. All `inputs` share one budget.
fn queued_batches(inputs: usize) -> usize {
    writer_batch_concurrency() / inputs.max(1)
}

/// Write each lane with `write`, which returns the actions for its files, its time in
/// [`DeltaWriter::write`] and the time of its column tasks, both in milliseconds. The first
/// error stops all writers.
async fn write_lanes<W, F>(
    mut lanes: WriterLanes,
    write: W,
) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)>
where
    W: Fn(SendableRecordBatchStream) -> F,
    F: Future<Output = DeltaResult<(Vec<Action>, u64, u64)>> + Send + 'static,
{
    let start = std::time::Instant::now();
    let mut writers = JoinSet::new();
    let mut actions = Vec::new();
    // The writers run at the same time, so the slowest one gives the time of the write.
    let mut longest_write_ms = 0;
    let mut write_time_ms = 0;
    let mut has_lanes = true;
    while has_lanes || !writers.is_empty() {
        tokio::select! {
            lane = lanes.next(), if has_lanes => match lane? {
                Some(lane) => {
                    writers.spawn(write(lane));
                }
                None => has_lanes = false,
            },
            Some(written) = writers.join_next() => {
                let (files, write_ms, encoding_ms) = written.map_err(|error| {
                    DeltaTableError::Generic(format!("writer task join error: {error}"))
                })??;
                actions.extend(files);
                longest_write_ms = longest_write_ms.max(write_ms);
                write_time_ms = write_time_ms.max(writer_time_ms(write_ms, encoding_ms));
            }
        }
    }
    let metrics = WriteExecutionPlanMetrics {
        scan_time_ms: (start.elapsed().as_millis() as u64).saturating_sub(longest_write_ms),
        write_time_ms,
    };
    Ok((actions, metrics))
}

async fn write_data_plan(
    context: Arc<TaskContext>,
    plan: Arc<dyn ExecutionPlan>,
    partition: Option<usize>,
    sink_config: WriteSinkConfig,
) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)> {
    let WriteSinkConfig {
        partition_columns,
        object_store,
        store_root: _,
        props,
        column_mapping,
    } = sink_config;
    let (plan, partition_columns, random_prefix_length) =
        apply_column_mapping_to_plan(plan, partition_columns, &column_mapping)?;
    let lanes = writer_lanes(
        context,
        plan.clone(),
        partition,
        &partition_columns,
        props.target_file_size(),
    )?;
    let config = WriterConfig::new(plan.schema().clone(), partition_columns, props)
        .with_random_prefix_length(random_prefix_length);
    write_lanes(lanes, |lane| {
        let store = object_store.clone();
        let config = config.clone();
        async move {
            // The batches that wait are in the lane already.
            let (adds, metrics) = write_streams_with_capacity(vec![lane], store, config, 1).await?;
            let actions = adds.into_iter().map(Action::Add).collect();
            Ok((actions, metrics.write_time_ms, metrics.encoding_time_ms))
        }
    })
    .await
}

/// Split a CDC-unioned batch into (normal-write rows, cdf rows) using Arrow compute,
/// avoiding the overhead of a DataFusion plan-and-execute cycle per batch.
///
/// Mirrors the original DataFusion filter semantics exactly:
/// - **normal side** (written to the data file): rows where `_change_type` is NOT IN
///   {"delete", "source_delete", "update_preimage"}. The `_change_type` column is stripped.
/// - **CDF side** (written to `_change_data`): rows where `_change_type` IS IN
///   {"delete", "insert", "update_preimage", "update_postimage"}.
///
/// As in SQL, a null `_change_type` matches neither filter, so the row is dropped from both
/// sides. Merge relies on this to drop source rows that no insert clause accepts.
fn split_cdc_batch(batch: &RecordBatch) -> DeltaResult<(RecordBatch, RecordBatch)> {
    use arrow::array::BooleanArray;
    use arrow::array::cast::AsArray;
    use arrow::compute::filter_record_batch;

    let cdc_idx = batch
        .schema()
        .index_of(CDC_COLUMN_NAME)
        .map_err(|_| DeltaTableError::generic("_change_type column not found in CDC batch"))?;

    let change_type_col = batch
        .column(cdc_idx)
        .as_string_opt::<i32>()
        .ok_or_else(|| {
            DeltaTableError::generic("_change_type column is not a Utf8 string array")
        })?;

    // Normal side: keep non-delete events and drop a null _change_type.
    // Mirrors `NOT IN ("delete", "source_delete", "update_preimage")`.
    let normal_mask: BooleanArray = change_type_col
        .iter()
        .map(|v| {
            v.map(|v| !matches!(v, "delete" | "source_delete" | "update_preimage"))
                .unwrap_or(false)
        })
        .collect();

    let mut normal_batch = filter_record_batch(batch, &normal_mask)
        .map_err(|e| DeltaTableError::Generic(format!("CDC normal-row filter failed: {e}")))?;
    // _change_type must not appear in the data file.
    normal_batch.remove_column(cdc_idx);

    // CDF side: only explicit change events; a null _change_type is dropped.
    // Mirrors `IN ("delete", "insert", "update_preimage", "update_postimage")`.
    let cdf_mask: BooleanArray = change_type_col
        .iter()
        .map(|v| {
            v.is_some_and(|v| {
                matches!(
                    v,
                    "delete" | "insert" | "update_preimage" | "update_postimage"
                )
            })
        })
        .collect();
    let cdf_batch = filter_record_batch(batch, &cdf_mask)
        .map_err(|e| DeltaTableError::Generic(format!("CDC cdf-row filter failed: {e}")))?;

    Ok((normal_batch, cdf_batch))
}

async fn write_cdc_plan(
    context: Arc<TaskContext>,
    plan: Arc<dyn ExecutionPlan>,
    partition: Option<usize>,
    sink_config: WriteSinkConfig,
) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)> {
    let WriteSinkConfig {
        partition_columns,
        object_store,
        store_root: _,
        props,
        column_mapping,
    } = sink_config;
    let (plan, partition_columns, random_prefix_length) =
        apply_column_mapping_to_plan(plan, partition_columns, &column_mapping)?;
    // Change data goes below `_change_data` in the same store, so paths come back table-relative.
    let cdf_store = object_store.clone();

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

    // One budget for both destinations of a change-data write.
    let target_file_size = props.target_file_size();
    let upload_budget = UploadBudget::for_write(target_file_size);
    let normal_config = WriterConfig::new(
        write_schema.clone(),
        partition_columns.clone(),
        props.clone(),
    )
    .with_random_prefix_length(random_prefix_length)
    .with_upload_budget(upload_budget.clone());

    let cdf_config = WriterConfig::new(cdf_schema.clone(), partition_columns.clone(), props)
        .with_random_prefix_length(random_prefix_length)
        .with_path_prefix(Some(Path::from(CHANGE_DATA_DIR)))
        .with_upload_budget(upload_budget);

    // Keep the previous single-writer fan-in path for unpartitioned tables.
    if partition_columns.is_empty() {
        let (tx_normal, mut rx_normal) = mpsc::channel::<RecordBatch>(writer_batch_concurrency());
        let (tx_cdf, mut rx_cdf) = mpsc::channel::<RecordBatch>(writer_batch_concurrency());

        let normal_writer_handle = tokio::task::spawn(async move {
            let mut writer = DeltaWriter::new(object_store, normal_config);
            let mut total_write_ms: u64 = 0;
            while let Some(batch) = rx_normal.recv().await {
                let wstart = std::time::Instant::now();
                writer.write(&batch).await?;
                total_write_ms += wstart.elapsed().as_millis() as u64;
            }
            let (adds, encoding_ms) = writer.close_timed().await?;
            Ok::<(Vec<Add>, u64, u64), DeltaTableError>((adds, total_write_ms, encoding_ms))
        });

        let cdf_writer_handle = tokio::task::spawn(async move {
            let mut writer = DeltaWriter::new(cdf_store, cdf_config);
            let mut total_write_ms: u64 = 0;
            while let Some(batch) = rx_cdf.recv().await {
                let wstart = std::time::Instant::now();
                writer.write(&batch).await?;
                total_write_ms += wstart.elapsed().as_millis() as u64;
            }
            let (adds, encoding_ms) = writer.close_timed().await?;
            Ok::<(Vec<Add>, u64, u64), DeltaTableError>((adds, total_write_ms, encoding_ms))
        });

        let partition_streams = match partition {
            Some(partition) => vec![plan.execute(partition, context)?],
            None => execute_stream_partitioned(plan, context)?,
        };
        let mut worker_handles = Vec::with_capacity(partition_streams.len());
        let scan_start = std::time::Instant::now();

        for mut partition_stream in partition_streams {
            let txn = tx_normal.clone();
            let txc = tx_cdf.clone();

            let h = tokio::task::spawn(async move {
                while let Some(maybe_batch) = partition_stream.next().await {
                    let batch = maybe_batch?;
                    let (normal_batch, cdf_batch) = split_cdc_batch(&batch)?;
                    txn.send(normal_batch).await.map_err(|_| {
                        DeltaTableError::Generic("normal writer closed unexpectedly".to_string())
                    })?;
                    txc.send(cdf_batch).await.map_err(|_| {
                        DeltaTableError::Generic("cdf writer closed unexpectedly".to_string())
                    })?;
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
        let (normal_adds, normal_write_ms, normal_encoding_ms) = match normal_join {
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
        let (cdf_adds, cdf_write_ms, cdf_encoding_ms) = match cdf_join {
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
        let mut cdf_actions = cdf_adds.into_iter().map(add_cdc_file).collect::<Vec<_>>();
        actions.append(&mut cdf_actions);

        let write_time_ms = writer_time_ms(normal_write_ms, normal_encoding_ms)
            + writer_time_ms(cdf_write_ms, cdf_encoding_ms);
        let scan_elapsed = scan_start.elapsed().as_millis() as u64;
        let scan_time_ms = scan_elapsed.saturating_sub(normal_write_ms + cdf_write_ms);

        let metrics = WriteExecutionPlanMetrics {
            scan_time_ms,
            write_time_ms,
        };

        return Ok((actions, metrics));
    }

    let lanes = writer_lanes(
        context,
        plan,
        partition,
        &partition_columns,
        target_file_size,
    )?;
    write_lanes(lanes, |mut lane| {
        let mut normal_writer = DeltaWriter::new(object_store.clone(), normal_config.clone());
        let mut cdf_writer = DeltaWriter::new(cdf_store.clone(), cdf_config.clone());
        async move {
            let mut write_ms: u64 = 0;

            while let Some(maybe_batch) = lane.next().await {
                let batch = maybe_batch?;
                let (normal_batch, cdf_batch) = split_cdc_batch(&batch)?;

                let wstart = std::time::Instant::now();
                normal_writer.write(&normal_batch).await?;
                cdf_writer.write(&cdf_batch).await?;
                write_ms += wstart.elapsed().as_millis() as u64;
            }

            let (normal_adds, normal_encoding_ms) = normal_writer.close_timed().await?;
            let (cdf_adds, cdf_encoding_ms) = cdf_writer.close_timed().await?;
            let actions = normal_adds
                .into_iter()
                .map(Action::Add)
                .chain(cdf_adds.into_iter().map(add_cdc_file))
                .collect();
            Ok((actions, write_ms, normal_encoding_ms + cdf_encoding_ms))
        }
    })
    .await
}
