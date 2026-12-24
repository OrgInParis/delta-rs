//! A merge that knows the matched rows gives the same table and the same change data feed as one
//! that joins all rows.
use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{Int64Type, UInt64Type};
use datafusion::physical_plan::collect;
use datafusion::prelude::{SessionContext, col, lit, named_struct};
use rstest::rstest;

use super::{MergeBuilder, MergeMetrics};
use crate::delta_datafusion::StoredRows;
use crate::kernel::{DataType, PrimitiveType, StructType};
use crate::protocol::SaveMode;
use crate::test_utils::other_process::OtherProcess;
use crate::{DeltaResult, DeltaTable, TableProperty};

/// Rows with the keys `from..to`, one half of them in each of two partitions.
fn rows(from: i32, to: i32, text: &str) -> RecordBatch {
    let column = |value: &dyn Fn(i32) -> String| -> ArrayRef {
        Arc::new(StringArray::from_iter_values((from..to).map(value)))
    };
    RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(from..to)) as ArrayRef,
        ),
        (
            "part",
            column(&|id| if id % 2 == 0 { "even" } else { "od d" }.into()),
        ),
        ("text", column(&|id| format!("{text} {id}"))),
    ])
    .unwrap()
}

/// Three files in each of two partitions, with the keys 0 to 299. The files of the table hold a
/// struct, too, which a clause can set in part.
async fn stored(change_data_feed: bool) -> DeltaTable {
    stored_in(DeltaTable::new_in_memory(), change_data_feed).await
}

async fn stored_in(table: DeltaTable, change_data_feed: bool) -> DeltaTable {
    let inner = StructType::try_new([
        crate::kernel::StructField::nullable("a", DataType::Primitive(PrimitiveType::Integer)),
        crate::kernel::StructField::nullable("b", DataType::Primitive(PrimitiveType::String)),
    ])
    .unwrap();
    let mut table = table
        .create()
        .with_column(
            "id",
            DataType::Primitive(PrimitiveType::Integer),
            true,
            None,
        )
        .with_column(
            "part",
            DataType::Primitive(PrimitiveType::String),
            true,
            None,
        )
        .with_column(
            "text",
            DataType::Primitive(PrimitiveType::String),
            true,
            None,
        )
        .with_column("inner", DataType::Struct(Box::new(inner)), true, None)
        .with_partition_columns(["part"])
        .with_configuration_property(
            TableProperty::EnableChangeDataFeed,
            Some(if change_data_feed { "true" } else { "false" }),
        )
        .await
        .unwrap();
    for start in [0, 100, 200] {
        let batch = SessionContext::new()
            .read_batch(rows(start, start + 100, "old"))
            .unwrap()
            .with_column(
                "inner",
                named_struct(vec![lit("a"), col("id"), lit("b"), col("text")]),
            )
            .unwrap()
            .collect()
            .await
            .unwrap();
        table = table
            .write(batch)
            .with_save_mode(SaveMode::Append)
            .await
            .unwrap();
    }
    table
}

/// The places of the stored rows with one of `keys`.
async fn places(table: &DeltaTable, keys: &[i32]) -> StoredRows {
    let provider = table
        .table_provider()
        .with_file_column("file")
        .with_row_offset_column("row")
        .await
        .unwrap();
    let keys = keys.iter().map(|key| lit(*key)).collect();
    let batches = SessionContext::new()
        .read_table(provider)
        .unwrap()
        .filter(col("id").in_list(keys, false))
        .unwrap()
        .select([
            datafusion::prelude::cast(col("file"), arrow_schema::DataType::Utf8).alias("file"),
            col("row"),
        ])
        .unwrap()
        .collect()
        .await
        .unwrap();
    let mut places = Vec::new();
    for batch in &batches {
        let files = batch.column(0).as_string::<i32>();
        let rows = batch.column(1).as_primitive::<UInt64Type>();
        places.extend(
            files
                .iter()
                .zip(rows.values())
                .map(|(file, row)| (file.unwrap().to_owned(), *row)),
        );
    }
    places.into_iter().collect()
}

/// The source has the keys `from..to`. Of the rows that it matches, those with a key divisible by
/// ten are deleted, those with a key divisible by seven stay as they are, and the others change.
fn merge(table: &DeltaTable, source: RecordBatch) -> MergeBuilder {
    table
        .clone()
        .merge(
            SessionContext::new().read_batch(source).unwrap(),
            col("target.id").eq(col("source.id")),
        )
        .with_source_alias("source")
        .with_target_alias("target")
        .when_matched_delete(|delete| delete.predicate((col("source.id") % lit(10)).eq(lit(0))))
        .unwrap()
        .when_matched_update(|update| {
            update
                .predicate((col("source.id") % lit(7)).not_eq(lit(0)))
                .update("text", col("source.text"))
                .update("inner.b", col("source.text"))
        })
        .unwrap()
        .when_not_matched_insert(|insert| {
            insert
                .set("id", col("source.id"))
                .set("part", col("source.part"))
                .set("text", col("source.text"))
        })
        .unwrap()
}

async fn text(table: &DeltaTable) -> String {
    let rows = SessionContext::new()
        .read_table(table.table_provider().await.unwrap())
        .unwrap()
        .sort(vec![col("id").sort(true, true)])
        .unwrap()
        .collect()
        .await
        .unwrap();
    arrow::util::pretty::pretty_format_batches(&rows)
        .unwrap()
        .to_string()
}

/// The change data feed of the last version.
async fn changes(table: &DeltaTable) -> Vec<String> {
    let context = SessionContext::new();
    let scan = table
        .clone()
        .scan_cdf()
        .with_starting_version(table.version().unwrap())
        .build(&context.state(), None)
        .await
        .unwrap();
    let mut lines = Vec::new();
    for mut batch in collect(scan, context.task_ctx()).await.unwrap() {
        let time = batch.schema().index_of("_commit_timestamp").unwrap();
        batch.remove_column(time);
        let text = arrow::util::pretty::pretty_format_batches(&[batch])
            .unwrap()
            .to_string();
        lines.extend(
            text.lines()
                .filter(|line| line.starts_with('|') && !line.contains("_change_type"))
                .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" ")),
        );
    }
    lines.sort_unstable();
    lines
}

fn counts(metrics: &MergeMetrics) -> [usize; 8] {
    [
        metrics.num_source_rows,
        metrics.num_target_rows_inserted,
        metrics.num_target_rows_updated,
        metrics.num_target_rows_deleted,
        metrics.num_target_rows_copied,
        metrics.num_output_rows,
        metrics.num_target_files_removed,
        metrics.num_target_files_scanned,
    ]
}

fn files(table: &DeltaTable) -> Vec<String> {
    let mut files: Vec<_> = table.get_file_uris().unwrap().collect();
    files.sort_unstable();
    files
}

#[rstest]
#[tokio::test]
async fn the_table_and_its_changes_are_the_same(#[values(true, false)] change_data_feed: bool) {
    let table = stored(change_data_feed).await;
    // A second table, because each of the two merges commits a version.
    let other = stored(change_data_feed).await;
    // The files with the keys 0 to 99 have no match. 15 of the source rows are new.
    let source = rows(180, 315, "new");
    let matched = places(&other, &(180..300).collect::<Vec<_>>()).await;
    assert_eq!(matched.files().count(), 4);

    let (joined, expected) = merge(&table, source.clone()).await.unwrap();
    let (copied, actual) = merge(&other, source)
        .with_matched_rows(matched)
        .await
        .unwrap();

    assert_eq!(text(&copied).await, text(&joined).await);
    assert!(
        text(&copied)
            .await
            .contains("| 199 | od d | new 199 | {a: 199, b: new 199} |")
    );
    // 12 of 120 matched rows are deleted, 15 others stay because of seven.
    assert_eq!(counts(&actual), [135, 15, 93, 12, 95, 203, 4, 4]);
    assert_eq!(counts(&actual), counts(&expected));
    let old = files(&other);
    let of_old = |now: Vec<String>| now.into_iter().filter(|file| old.contains(file)).count();
    assert_eq!(of_old(files(&copied)), 2);
    if change_data_feed {
        let changes = changes(&copied).await;
        assert_eq!(changes, self::changes(&joined).await);
        assert_eq!(changes.len(), 15 + 2 * 93 + 12);
    }
}

/// Each task of another process writes files of its own. The changed rows of a file must not get
/// one, and neither must new rows.
#[tokio::test]
async fn the_rows_of_the_source_get_into_the_files_of_the_copied_ones() {
    let directories = [tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap()];
    let empty = |directory: &tempfile::TempDir| {
        DeltaTable::try_from_url(url::Url::from_directory_path(directory.path()).unwrap())
    };
    let table = stored_in(empty(&directories[0]).await.unwrap(), true).await;
    let other = stored_in(empty(&directories[1]).await.unwrap(), true).await;
    let process = Arc::new(OtherProcess::default());
    let session = || Arc::new(process.session(4));
    let changed = [1, 2, 101, 102, 201, 202];
    let new = [300, 302];
    let source = |table: &DeltaTable| {
        let rows = rows(0, 303, "new");
        let ids = rows.column(0).as_primitive::<arrow::datatypes::Int32Type>();
        let keep = ids
            .iter()
            .map(|id| id.map(|id| changed.contains(&id) || new.contains(&id)));
        let keep = arrow::array::BooleanArray::from_iter(keep);
        let rows = arrow::compute::filter_record_batch(&rows, &keep).unwrap();
        let rows = SessionContext::new().read_batch(rows).unwrap();
        table
            .clone()
            .merge(rows, col("target.id").eq(col("source.id")))
            .with_source_alias("source")
            .with_target_alias("target")
            .when_matched_update(|update| update.update("text", col("source.text")))
            .unwrap()
            .when_not_matched_insert(|insert| {
                insert
                    .set("id", col("source.id"))
                    .set("part", col("source.part"))
            })
            .unwrap()
            .with_session_state(session())
    };

    let (joined, _) = source(&table).await.unwrap();
    let (copied, metrics) = source(&other)
        .with_matched_rows(places(&other, &changed).await)
        .await
        .unwrap();

    assert_eq!(text(&copied).await, text(&joined).await);
    assert_eq!(changes(&copied).await, changes(&joined).await);
    assert_eq!(metrics.num_target_files_removed, 6);
    assert_eq!(metrics.num_target_rows_copied, 294);
    assert_eq!(metrics.num_target_rows_inserted, 2);
    let of_file = |table: &DeltaTable| -> Vec<usize> {
        let files = table.snapshot().unwrap().log_data();
        files
            .iter()
            .map(|file| file.num_records().unwrap())
            .collect()
    };
    // Each task writes at most one file for each partition of the table that its files belong to.
    assert!(of_file(&copied).len() <= 6);
    assert!(
        of_file(&copied).iter().all(|rows| *rows >= 50),
        "{:?}",
        of_file(&copied)
    );
    let plans = process.plans.lock().unwrap();
    assert!(plans[1].contains("MergeOutput"), "{}", plans[1]);
}

#[tokio::test]
async fn without_a_match_the_rows_are_only_added() {
    let table = stored(true).await;
    let (merged, metrics) = merge(&table, rows(300, 304, "new"))
        .with_matched_rows(StoredRows::default())
        .await
        .unwrap();
    assert_eq!(counts(&metrics), [4, 4, 0, 0, 0, 4, 0, 0]);
    let now = files(&merged);
    assert!(files(&table).iter().all(|file| now.contains(file)));
    assert_eq!(changes(&merged).await.len(), 4);
}

#[tokio::test]
async fn a_file_whose_matched_rows_do_not_change_keeps_all_rows() {
    let table = stored(true).await;
    // Seven divides both keys, so no clause takes these rows.
    let (merged, metrics) = merge(&table, rows(7, 8, "new"))
        .with_matched_rows(places(&table, &[7]).await)
        .await
        .unwrap();
    assert_eq!(counts(&metrics), [1, 0, 0, 0, 50, 50, 1, 1]);
    assert_eq!(text(&merged).await, text(&table).await);
}

#[tokio::test]
async fn two_source_rows_for_one_stored_row_are_refused() {
    let table = stored(false).await;
    let source = rows(11, 12, "new");
    let twice = arrow::compute::concat_batches(&source.schema(), [&source, &source]).unwrap();
    let refused = |result: DeltaResult<_>| match result {
        Ok(_) => panic!("the merge was not refused"),
        Err(error) => error.to_string(),
    };
    let expected = refused(merge(&table, twice.clone()).await);
    let matched = places(&table, &[11]).await;
    let actual = refused(merge(&table, twice).with_matched_rows(matched).await);
    assert_eq!(actual, expected);
}

#[tokio::test]
async fn a_row_that_is_not_stored_is_refused() {
    let table = stored(false).await;
    let matched = places(&table, &[11]).await;
    let file = matched.files().next().unwrap().to_owned();
    for (matched, expected) in [
        ((file.clone(), 50), "A selected row is not in its file"),
        ((file + ".other", 0), "missing files"),
    ] {
        let error = merge(&table, rows(11, 12, "new"))
            .with_matched_rows([matched].into_iter().collect())
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{error}");
    }
}

/// Such a merge needs all stored rows, or adds columns to them.
#[rstest]
#[tokio::test]
async fn a_merge_that_touches_other_rows_reads_all(#[values(true, false)] schema: bool) {
    let table = stored(true).await;
    let other = stored(true).await;
    let build = |table| {
        let merge = merge(table, rows(11, 14, "new"));
        if schema {
            merge.with_merge_schema(true)
        } else {
            merge
                .when_not_matched_by_source_delete(|delete| {
                    delete.predicate(col("target.id").lt(lit(5)))
                })
                .unwrap()
        }
    };
    let (joined, _) = build(&table).await.unwrap();
    let matched = places(&other, &[11, 12, 13]).await;
    let (merged, metrics) = build(&other).with_matched_rows(matched).await.unwrap();
    assert_eq!(metrics.num_target_rows_deleted, if schema { 0 } else { 5 });
    assert_eq!(text(&merged).await, text(&joined).await);
    assert_eq!(changes(&merged).await, changes(&joined).await);
}

#[tokio::test]
async fn the_copied_rows_are_counted() {
    let table = stored(false).await;
    let (merged, metrics) = merge(&table, rows(1, 2, "new"))
        .with_matched_rows(places(&table, &[1]).await)
        .await
        .unwrap();
    assert_eq!(metrics.num_target_rows_copied, 49);
    let count = SessionContext::new()
        .read_table(merged.table_provider().await.unwrap())
        .unwrap()
        .aggregate(
            vec![],
            vec![datafusion::functions_aggregate::expr_fn::count(lit(1))],
        )
        .unwrap()
        .collect()
        .await
        .unwrap();
    let count: &Int64Array = count[0].column(0).as_primitive::<Int64Type>();
    assert_eq!(count.value(0), 300);
}
