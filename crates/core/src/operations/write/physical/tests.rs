//! Operations whose files another process writes.
//!
//! Each test compares such an operation with the same one in this process, and both with values
//! that were worked out by hand.

use arrow_array::{Array, Int64Array, StringArray};
use datafusion::catalog::memory::MemorySourceConfig;
use datafusion::execution::SessionState;
use datafusion::physical_plan::displayable;
use datafusion::prelude::{DataFrame, SessionContext, col, lit};
use object_store::memory::InMemory;
use rstest::rstest;
use serde_json::{Value, json};
use tempfile::TempDir;

use super::*;
use crate::datafile::DeltaWriterProperties;
use crate::delta_datafusion::cdf::scan::DeltaCdfTableProvider;
use crate::delta_datafusion::create_session;
use crate::kernel::{Add, AddCDCFile, DataType as DeltaType, Remove};
use crate::logstore::get_actions;
use crate::protocol::SaveMode;
use crate::test_utils::other_process::OtherProcess;
use crate::{DeltaTable, DeltaTableError, TableProperty};

/// A row of the table `orders`: `(id, region, amount)`.
type Order = (i64, &'static str, Option<i64>);

const FIRST: [Order; 4] = [
    (1, "north", Some(10)),
    (2, "north", Some(20)),
    (3, "south", Some(30)),
    (4, "south", None),
];
const SECOND: [Order; 2] = [(5, "south", Some(50)), (6, "west", Some(60))];

fn batch(orders: &[Order]) -> RecordBatch {
    RecordBatch::try_from_iter_with_nullable([
        (
            "id",
            Arc::new(Int64Array::from_iter_values(orders.iter().map(|row| row.0)))
                as Arc<dyn Array>,
            true,
        ),
        (
            "region",
            Arc::new(StringArray::from_iter_values(
                orders.iter().map(|row| row.1),
            )),
            true,
        ),
        (
            "amount",
            Arc::new(Int64Array::from_iter(orders.iter().map(|row| row.2))),
            true,
        ),
    ])
    .unwrap()
}

/// The table `orders` with [`FIRST`] in version 1 and [`SECOND`] in version 2.
async fn orders(change_feed: bool) -> (TempDir, DeltaTable) {
    let directory = tempfile::tempdir().unwrap();
    let url = Url::from_directory_path(directory.path().canonicalize().unwrap()).unwrap();
    let mut table = DeltaTable::try_from_url(url)
        .await
        .unwrap()
        .create()
        .with_column("id", DeltaType::LONG, true, None)
        .with_column("region", DeltaType::STRING, true, None)
        .with_column("amount", DeltaType::LONG, true, None)
        .with_partition_columns(["region"])
        .with_configuration_property(
            TableProperty::EnableChangeDataFeed,
            Some(change_feed.to_string()),
        )
        .await
        .unwrap();
    for rows in [batch(&FIRST), batch(&SECOND)] {
        table = table.write([rows]).await.unwrap();
    }
    (directory, table)
}

/// The rows of `frame` as text, in order.
async fn rows(frame: DataFrame) -> Vec<String> {
    let batches = frame.collect().await.unwrap();
    let mut rows = Vec::new();
    for batch in batches {
        let columns = batch
            .columns()
            .iter()
            .map(|column| {
                arrow_cast::display::ArrayFormatter::try_new(
                    column,
                    &arrow_cast::display::FormatOptions::default().with_null("-"),
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        for row in 0..batch.num_rows() {
            let values = columns.iter().map(|column| column.value(row).to_string());
            rows.push(values.collect::<Vec<_>>().join(" "));
        }
    }
    rows.sort_unstable();
    rows
}

/// What an operation left behind.
#[derive(Debug, PartialEq)]
struct Outcome {
    /// `id region amount`
    rows: Vec<String>,
    /// `_change_type id region amount` of the last version, for a table with a change feed
    changes: Vec<String>,
    /// The metrics of the operation without its times
    metrics: Value,
    /// The number of files that the last commit removed
    removed_files: usize,
}

impl Outcome {
    async fn of(table: &DeltaTable, mut metrics: Value, change_feed: bool) -> Self {
        let session = create_session().into_inner();
        let provider = table.table_provider().await.unwrap();
        let columns = [col("id"), col("region"), col("amount")];
        let current = session.read_table(provider).unwrap();
        let current = rows(current.select(columns.clone()).unwrap()).await;
        let version = table.version().unwrap();
        let changes = if change_feed {
            let feed = table.clone().scan_cdf().with_starting_version(version);
            let feed = Arc::new(DeltaCdfTableProvider::try_new(feed).unwrap());
            let columns = [vec![col("_change_type")], columns.to_vec()].concat();
            rows(session.read_table(feed).unwrap().select(columns).unwrap()).await
        } else {
            Vec::new()
        };

        if let Some(metrics) = metrics.as_object_mut() {
            metrics.retain(|name, _| !name.ends_with("_ms"));
        }
        let entry = table.log_store().read_commit_entry(version).await.unwrap();
        let actions = get_actions(version, &entry.unwrap()).unwrap();
        let is_removed_file = |action: &&Action| matches!(action, Action::Remove(_));
        Self {
            rows: current,
            changes,
            metrics,
            removed_files: actions.iter().filter(is_removed_file).count(),
        }
    }
}

/// The outcome of `operation` in this process, after a check that another process gives the same.
async fn outcome(
    change_feed: bool,
    operation: impl AsyncFn(DeltaTable, SessionState) -> DeltaResult<(DeltaTable, Value)>,
) -> Outcome {
    let (_directory, table) = orders(change_feed).await;
    let mut session = create_session().state();
    session
        .config_mut()
        .options_mut()
        .execution
        .target_partitions = 1;
    let (table, metrics) = operation(table, session).await.unwrap();
    let expected = Outcome::of(&table, metrics, change_feed).await;

    let (_directory, table) = orders(change_feed).await;
    let process = Arc::new(OtherProcess::default());
    let (table, metrics) = operation(table, process.session(1)).await.unwrap();
    let actual = Outcome::of(&table, metrics, change_feed).await;
    let plans = process.plans.lock().unwrap();
    assert!(!plans.is_empty(), "the other process has written nothing");
    assert_eq!(actual, expected, "{plans:#?}");
    expected
}

fn metrics(value: impl serde::Serialize) -> Value {
    serde_json::to_value(value).unwrap()
}

#[rstest]
#[tokio::test]
async fn an_append(#[values(false, true)] change_feed: bool) {
    let written = outcome(change_feed, async |table, session| {
        let table = table
            .write([batch(&[(7, "north", Some(70)), (8, "east", None)])])
            .with_session_state(Arc::new(session))
            .await?;
        Ok((table, Value::Null))
    })
    .await;
    assert_eq!(
        written.rows,
        [
            "1 north 10",
            "2 north 20",
            "3 south 30",
            "4 south -",
            "5 south 50",
            "6 west 60",
            "7 north 70",
            "8 east -"
        ]
    );
    assert_eq!(written.removed_files, 0);
    if change_feed {
        assert_eq!(written.changes, ["insert 7 north 70", "insert 8 east -"]);
    }
}

#[rstest]
#[tokio::test]
async fn an_overwrite_of_some_rows(#[values(false, true)] change_feed: bool) {
    let written = outcome(change_feed, async |table, session| {
        let table = table
            .write([batch(&[(9, "south", Some(90))])])
            .with_save_mode(SaveMode::Overwrite)
            .with_replace_where("id >= 4 AND region = 'south'")
            .with_session_state(Arc::new(session))
            .await?;
        Ok((table, Value::Null))
    })
    .await;
    assert_eq!(
        written.rows,
        [
            "1 north 10",
            "2 north 20",
            "3 south 30",
            "6 west 60",
            "9 south 90"
        ]
    );
    assert_eq!(written.removed_files, 2);
    if change_feed {
        assert_eq!(
            written.changes,
            ["delete 4 south -", "delete 5 south 50", "insert 9 south 90"]
        );
    }
}

#[rstest]
#[tokio::test]
async fn an_update(#[values(false, true)] change_feed: bool) {
    let written = outcome(change_feed, async |table, session| {
        let (table, report) = table
            .update()
            .with_predicate(col("id").lt_eq(lit(2_i64)).or(col("id").eq(lit(6_i64))))
            .with_update("amount", col("amount") + lit(1_i64))
            .with_update("region", "CASE WHEN id = 2 THEN 'east' ELSE region END")
            .with_session_state(Arc::new(session))
            .await?;
        Ok((table, metrics(report)))
    })
    .await;
    assert_eq!(
        written.rows,
        [
            "1 north 11",
            "2 east 21",
            "3 south 30",
            "4 south -",
            "5 south 50",
            "6 west 61"
        ]
    );
    assert_eq!(
        written.metrics,
        json!({"num_added_files": 3, "num_removed_files": 2, "num_updated_rows": 3, "num_copied_rows": 0})
    );
    if change_feed {
        assert_eq!(
            written.changes,
            [
                "update_postimage 1 north 11",
                "update_postimage 2 east 21",
                "update_postimage 6 west 61",
                "update_preimage 1 north 10",
                "update_preimage 2 north 20",
                "update_preimage 6 west 60",
            ]
        );
    }
}

#[rstest]
#[tokio::test]
async fn a_delete(#[values(false, true)] change_feed: bool) {
    let written = outcome(change_feed, async |table, session| {
        let (table, report) = table
            .delete()
            .with_predicate("amount IS NULL OR id = 5")
            .with_session_state(Arc::new(session))
            .await?;
        Ok((table, metrics(report)))
    })
    .await;
    assert_eq!(
        written.rows,
        ["1 north 10", "2 north 20", "3 south 30", "6 west 60"]
    );
    // The file with the rows 3 and 4 is written again without 4. The file of 5 has no other row.
    for (metric, expected) in [
        ("num_removed_files", 2),
        ("num_deleted_rows", 2),
        ("num_copied_rows", 1),
    ] {
        assert_eq!(written.metrics[metric], expected, "{metric}: {written:#?}");
    }
    if change_feed {
        assert_eq!(written.changes, ["delete 4 south -", "delete 5 south 50"]);
    }
}

/// The source of the merge tests. The rows match 1, 2 and 4, and 7 is new.
fn changes() -> DataFrame {
    let rows = batch(&[
        (1, "north", Some(100)),
        (2, "north", None),
        (4, "south", Some(400)),
        (7, "west", Some(700)),
    ]);
    SessionContext::new().read_batch(rows).unwrap()
}

#[rstest]
#[tokio::test]
async fn a_merge(#[values(false, true)] change_feed: bool) {
    let written = outcome(change_feed, async |table, session| {
        let (table, report) = table
            .merge(changes(), "target.id = source.id")
            .with_source_alias("source")
            .with_target_alias("target")
            .with_session_state(Arc::new(session))
            .when_matched_delete(|delete| delete.predicate("source.amount IS NULL"))?
            .when_matched_update(|update| update.update("amount", "source.amount"))?
            .when_not_matched_insert(|insert| {
                insert
                    .set("id", "source.id")
                    .set("region", "source.region")
                    .set("amount", "source.amount")
            })?
            .when_not_matched_by_source_delete(|delete| delete.predicate("target.id = 6"))?
            .await?;
        Ok((table, metrics(report)))
    })
    .await;
    assert_eq!(
        written.rows,
        [
            "1 north 100",
            "3 south 30",
            "4 south 400",
            "5 south 50",
            "7 west 700"
        ]
    );
    for (metric, expected) in [
        ("num_source_rows", 4),
        ("num_target_rows_inserted", 1),
        ("num_target_rows_updated", 2),
        ("num_target_rows_deleted", 2),
        // 3 is in the file of 4. The file of 5 has no change, so it stays.
        ("num_target_rows_copied", 1),
        ("num_output_rows", 4),
        ("num_target_files_removed", 3),
    ] {
        assert_eq!(written.metrics[metric], expected, "{metric}: {written:#?}");
    }
    if change_feed {
        assert_eq!(
            written.changes,
            [
                "delete 2 north 20",
                "delete 6 west 60",
                "insert 7 west 700",
                "update_postimage 1 north 100",
                "update_postimage 4 south 400",
                "update_preimage 1 north 10",
                "update_preimage 4 south -",
            ]
        );
    }
}

/// The rows of two inputs of one target row are found in different partitions.
#[tokio::test]
async fn observations_of_several_partitions_add_up() {
    let (_directory, table) = orders(false).await;
    let process = Arc::new(OtherProcess::default());
    let (table, report) = table
        .merge(changes(), "target.id = source.id")
        .with_source_alias("source")
        .with_target_alias("target")
        .with_session_state(Arc::new(process.session(4)))
        .when_matched_update(|update| update.update("amount", lit(0_i64)))
        .unwrap()
        .await
        .unwrap();
    assert_eq!(report.num_source_rows, 4);
    assert_eq!(report.num_target_rows_updated, 3);
    assert_eq!(report.num_target_rows_copied, 1);
    assert_eq!(report.num_target_files_removed, 2);
    let outcome = Outcome::of(&table, Value::Null, false).await;
    assert_eq!(
        outcome.rows,
        [
            "1 north 0",
            "2 north 0",
            "3 south 30",
            "4 south 0",
            "5 south 50",
            "6 west 60"
        ]
    );
}

#[tokio::test]
async fn an_error_of_the_other_process_keeps_its_type_and_leaves_the_table_unchanged() {
    let (_directory, table) = orders(false).await;
    let table = table
        .add_constraint()
        .with_constraint("small", "id < 100")
        .await
        .unwrap();
    let version = table.version();
    let process = Arc::new(OtherProcess::default());
    let error = table
        .clone()
        .write([batch(&[(700, "north", Some(70))])])
        .with_session_state(Arc::new(process.session(1)))
        .await
        .unwrap_err();
    let text = error.to_string();
    assert!(text.contains("small") && text.contains("700"), "{text}");
    let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(&error);
    while let Some(current) = cause
        && !matches!(
            current.downcast_ref(),
            Some(DeltaTableError::InvalidData { .. })
        )
    {
        cause = current.source();
    }
    assert!(cause.is_some(), "{error:?}");

    // Two source rows for one target row.
    let twice = changes().union(changes()).unwrap();
    let error = table
        .clone()
        .merge(twice, "target.id = source.id")
        .with_source_alias("source")
        .with_target_alias("target")
        .with_session_state(Arc::new(process.session(1)))
        .when_matched_update(|update| update.update("amount", "source.amount"))
        .unwrap()
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("multiple source rows"),
        "{error}"
    );
    assert_eq!(table.log_store().get_latest_version(0).await.ok(), version);
}

/// The rows of `partitions` as a plan, and the settings of a write into `directory`.
fn write_of(
    directory: &TempDir,
    partitions: &[Vec<RecordBatch>],
    partition_columns: &[&str],
) -> (Arc<dyn ExecutionPlan>, WriteSinkConfig) {
    let schema = batch(&[]).schema();
    let input = MemorySourceConfig::try_new_exec(partitions, schema, None).unwrap();
    let config = WriteSinkConfig {
        partition_columns: partition_columns.iter().map(ToString::to_string).collect(),
        // A process writes to the store that it has itself for the table.
        object_store: Arc::new(InMemory::new()),
        store_root: Url::from_directory_path(directory.path().canonicalize().unwrap()).unwrap(),
        props: DeltaWriterProperties::default(),
        column_mapping: None,
    };
    (input, config)
}

/// The text of a plan can reach a log, so it must not have the options of the store.
#[test]
fn the_text_of_a_write_names_its_target_and_not_its_store() {
    let directory = tempfile::tempdir().unwrap();
    let (_, config) = write_of(&directory, &[], &["id"]);
    let (root, size) = (config.store_root.as_str(), config.props.target_file_size());
    assert_eq!(
        format!("{config:?}"),
        format!(
            "WriteSinkConfig {{ partition_columns: [\"id\"], store_root: {root:?}, \
             target_file_size: {size:?}, column_mapping: false, .. }}"
        )
    );
}

/// The batches that `partition` of a distributed write returns in a new session.
async fn results(write: &DeltaWriteExec, partition: usize) -> Result<Vec<RecordBatch>> {
    write
        .execute(partition, SessionContext::new().task_ctx())?
        .try_collect()
        .await
}

#[tokio::test]
async fn the_actions_of_many_files_come_in_batches() {
    let directory = tempfile::tempdir().unwrap();
    let orders: Vec<Order> = (0..130).map(|id| (id, "north", Some(id))).collect();
    let (input, config) = write_of(&directory, &[vec![batch(&orders)]], &["id"]);
    let write = DeltaWriteExec::try_new(input, config, false).unwrap();

    let batches = results(&write, 0).await.unwrap();

    let sizes: Vec<_> = batches.iter().map(RecordBatch::num_rows).collect();
    assert_eq!(sizes, [1, 128, 2]);
    let mut ids = Vec::new();
    for batch in &batches {
        for action in decode_write_result(batch).unwrap().0 {
            let Action::Add(file) = action else {
                panic!("{action:?}");
            };
            assert!(directory.path().join(&file.path).exists(), "{}", file.path);
            ids.push(file.partition_values["id"].clone().unwrap());
        }
    }
    ids.sort_by_key(|id| id.parse::<i64>().unwrap());
    let expected: Vec<_> = (0..130).map(|id: i64| id.to_string()).collect();
    assert_eq!(ids, expected);
}

#[tokio::test]
async fn each_partition_writes_its_own_rows() {
    let directory = tempfile::tempdir().unwrap();
    let rows = [vec![batch(&FIRST[..1])], vec![], vec![batch(&FIRST[1..])]];
    let (input, config) = write_of(&directory, &rows, &[]);
    let write = Arc::new(DeltaWriteExec::try_new(input, config, false).unwrap());
    assert_eq!(write.properties().partitioning.partition_count(), 3);
    assert_eq!(write.children().len(), 1);

    let mut written = Vec::new();
    for partition in 0..3 {
        let batches = results(&write, partition).await.unwrap();
        // The first batch has the times, and stands for a write without files.
        let files: Vec<_> = batches
            .iter()
            .flat_map(|batch| decode_write_result(batch).unwrap().0)
            .collect();
        assert_eq!(batches.len(), 1 + files.len());
        written.push(match files.as_slice() {
            [Action::Add(file)] => {
                let stats = serde_json::from_str::<Value>(file.stats.as_deref().unwrap());
                stats.unwrap()["numRecords"].as_u64().unwrap()
            }
            [] => 0,
            files => panic!("{files:?}"),
        });
    }
    assert_eq!(written, [1, 0, 3]);

    let (other, _) = write_of(&directory, &[vec![batch(&SECOND)]], &[]);
    #[expect(deprecated, reason = "the method is still required")]
    let other = Arc::clone(&write).with_new_children(vec![other]).unwrap();
    assert_eq!(other.name(), "DeltaWriteExec");
    let text = displayable(other.as_ref()).indent(false).to_string();
    assert!(
        text.starts_with("DeltaWriteExec\n  DataSourceExec: "),
        "{text}"
    );
    let other = other.downcast_ref::<DeltaWriteExec>().unwrap();
    let batches = results(other, 0).await.unwrap();
    let actions = decode_write_result(&batches[1]).unwrap().0;
    let [Action::Add(file)] = actions.as_slice() else {
        panic!("{actions:?}");
    };
    let stats: Value = serde_json::from_str(file.stats.as_deref().unwrap()).unwrap();
    assert_eq!(stats["minValues"]["id"], 5);
    assert_eq!(stats["numRecords"], 2);

    let recompute = ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
    let error = write.replace_children(vec![], recompute).unwrap_err();
    assert_eq!(
        error.strip_backtrace(),
        "Error during planning: DeltaWriteExec requires one input"
    );
}

#[tokio::test]
async fn a_process_without_the_store_of_the_table_writes_nothing() {
    let directory = tempfile::tempdir().unwrap();
    let (input, mut config) = write_of(&directory, &[vec![batch(&FIRST)]], &[]);
    config.store_root = Url::parse("s3://bucket/orders/").unwrap();
    let write = DeltaWriteExec::try_new(input, config, false).unwrap();

    let error = results(&write, 0).await.unwrap_err();

    assert!(
        error
            .to_string()
            .contains("No suitable object store found for s3://bucket/orders/"),
        "{error}"
    );
}

#[test]
fn only_files_are_results_of_a_write() {
    let results = |actions: &[&[u8]], times: (&[u64], &[u64])| {
        RecordBatch::try_new(
            result_schema(),
            vec![
                Arc::new(BinaryArray::from_iter_values(actions)),
                Arc::new(UInt64Array::from(times.0.to_vec())),
                Arc::new(UInt64Array::from(times.1.to_vec())),
            ],
        )
        .unwrap()
    };
    let file = |action: Action| serde_json::to_vec(&action).unwrap();
    let add = file(Action::Add(Add {
        path: "a.parquet".into(),
        ..Default::default()
    }));
    let change = file(Action::Cdc(AddCDCFile {
        path: "_change_data/b.parquet".into(),
        ..Default::default()
    }));
    let removal = file(Action::Remove(Remove {
        path: "a.parquet".into(),
        ..Default::default()
    }));

    let (actions, times) =
        decode_write_result(&results(&[&add, &change], (&[3, 9], &[8, 2]))).unwrap();
    let paths = actions.iter().map(|action| match action {
        Action::Add(file) => file.path.as_str(),
        Action::Cdc(file) => file.path.as_str(),
        action => panic!("{action:?}"),
    });
    assert_eq!(
        paths.collect::<Vec<_>>(),
        ["a.parquet", "_change_data/b.parquet"]
    );
    assert_eq!((times.scan_time_ms, times.write_time_ms), (9, 8));

    let one = (&[0][..], &[0][..]);
    for (batch, reason) in [
        (
            results(&[&removal], one),
            "Execution error: File writer returned a transaction action",
        ),
        (
            batch(&FIRST),
            "Execution error: Unexpected Delta writer result schema",
        ),
        (
            results(&[b"{"], one),
            "External error: EOF while parsing an object at line 1 column 1",
        ),
    ] {
        let error = decode_write_result(&batch).err().unwrap();
        assert_eq!(error.strip_backtrace(), reason);
    }
}

/// The names of the columns in the files are those of the column mapping.
#[tokio::test]
async fn an_append_to_mapped_columns() {
    let directory = tempfile::tempdir().unwrap();
    let url = Url::from_directory_path(directory.path().canonicalize().unwrap()).unwrap();
    let table = DeltaTable::try_from_url(url)
        .await
        .unwrap()
        .create()
        .with_column("id", DeltaType::LONG, true, None)
        .with_column("region", DeltaType::STRING, true, None)
        .with_column("amount", DeltaType::LONG, true, None)
        .with_partition_columns(["region"])
        .with_configuration_property(TableProperty::ColumnMappingMode, Some("name"))
        .await
        .unwrap();
    let process = Arc::new(OtherProcess::default());

    let table = table
        .write([batch(&FIRST)])
        .with_session_state(Arc::new(process.session(1)))
        .await
        .unwrap();

    let plans = process.plans.lock().unwrap().concat();
    assert!(plans.contains("DeltaWriteExec"), "{plans}");
    let written = Outcome::of(&table, Value::Null, false).await;
    assert_eq!(
        written.rows,
        ["1 north 10", "2 north 20", "3 south 30", "4 south -"]
    );
    let entry = table.log_store().read_commit_entry(1).await.unwrap();
    for action in get_actions(1, &entry.unwrap()).unwrap() {
        if let Action::Add(file) = action {
            let (column, _) = file.partition_values.iter().next().unwrap();
            assert!(column.starts_with("col-"), "{file:?}");
        }
    }
}
