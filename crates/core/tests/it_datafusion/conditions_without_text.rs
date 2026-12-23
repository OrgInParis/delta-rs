//! A commit describes the condition of its operation as SQL text. An interval has no such text.
//! The operation runs all the same, and counts as one that reads the whole table.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{Int64Array, RecordBatch, TimestampMicrosecondArray};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use datafusion::common::{Column, ScalarValue};
use datafusion::logical_expr::{Expr, lit};
use datafusion::prelude::SessionContext;
use deltalake_core::delta_datafusion::create_session;
use deltalake_core::kernel::transaction::TransactionError;
use deltalake_core::{DeltaResult, DeltaTable, DeltaTableError};
use futures::TryStreamExt as _;
use serde_json::Value;

const HOUR: i64 = 3_600_000_000;

/// The rows `id`, `ordered`, `delivered` and `late`, each delivered as many hours later as its id
fn rows(ids: &[i64]) -> DeltaResult<RecordBatch> {
    let time = DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()));
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("ordered", time.clone(), true),
        Field::new("delivered", time, true),
        Field::new("late", DataType::Int64, true),
    ]);
    let times = |values: Vec<i64>| TimestampMicrosecondArray::from(values).with_timezone("UTC");
    Ok(RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(times(vec![0; ids.len()])),
            Arc::new(times(ids.iter().map(|id| id * HOUR).collect())),
            Arc::new(Int64Array::from(vec![0; ids.len()])),
        ],
    )?)
}

fn column(relation: Option<&str>, name: &str) -> Column {
    Column::new(relation, name)
}

/// `delivered > ordered + INTERVAL '2 days'`
fn late(relation: Option<&str>) -> Expr {
    let [delivered, ordered] =
        ["delivered", "ordered"].map(|name| Expr::Column(column(relation, name)));
    delivered.gt(ordered + lit(ScalarValue::new_interval_mdn(0, 2, 0)))
}

async fn table() -> DeltaResult<DeltaTable> {
    let table = DeltaTable::new_in_memory();
    table.write(vec![rows(&[1, 50, 60])?]).await
}

/// The `id` and `late` of each row
async fn select(table: &DeltaTable) -> DeltaResult<Vec<(i64, i64)>> {
    let session: SessionContext = create_session().into();
    table.update_datafusion_session(&session.state())?;
    session.register_table("target", table.table_provider().await?)?;
    let query = "SELECT id, late FROM target ORDER BY id";
    let mut rows = Vec::new();
    for batch in session.sql(query).await?.collect().await? {
        let [ids, late] = [0, 1].map(|index| batch.column(index).as_primitive::<Int64Type>());
        rows.extend(
            ids.values()
                .iter()
                .copied()
                .zip(late.values().iter().copied()),
        );
    }
    Ok(rows)
}

/// The name and the parameters that the last commit holds for its operation
async fn operation(table: &DeltaTable) -> DeltaResult<(String, Value)> {
    let commit = table.history(Some(1)).try_next().await?.unwrap();
    let parameters = serde_json::to_value(commit.operation_parameters)?;
    Ok((commit.operation.unwrap(), parameters))
}

#[tokio::test]
async fn a_delete_runs() -> DeltaResult<()> {
    let (table, metrics) = table().await?.delete().with_predicate(late(None)).await?;
    assert_eq!(metrics.num_deleted_rows, Some(2));
    assert_eq!(select(&table).await?, [(1, 0)]);
    let (name, parameters) = operation(&table).await?;
    assert_eq!(name, "DELETE");
    assert_eq!(parameters.get("predicate"), None);
    Ok(())
}

#[tokio::test]
async fn an_update_runs() -> DeltaResult<()> {
    let update = table().await?.update().with_predicate(late(None));
    let (table, metrics) = update.with_update("late", lit(1_i64)).await?;
    assert_eq!(metrics.num_updated_rows, 2);
    assert_eq!(select(&table).await?, [(1, 0), (50, 1), (60, 1)]);
    let (name, parameters) = operation(&table).await?;
    assert_eq!(name, "UPDATE");
    assert_eq!(parameters.get("predicate"), None);
    Ok(())
}

#[tokio::test]
async fn a_merge_runs() -> DeltaResult<()> {
    let (source, target) = (Some("source"), Some("target"));
    let same_id = Expr::Column(column(target, "id")).eq(Expr::Column(column(source, "id")));
    let session = SessionContext::new();
    // The condition is part of the join, of the filter on the target and of a clause
    let (table, metrics) = table()
        .await?
        .merge(
            session.read_batch(rows(&[1, 50, 70])?)?,
            same_id.and(late(target)),
        )
        .with_source_alias("source")
        .with_target_alias("target")
        .when_matched_update(|update| {
            update
                .predicate(late(source))
                .update(column(target, "late"), lit(1_i64))
        })?
        .await?;
    assert_eq!(metrics.num_target_rows_updated, 1);
    assert_eq!(select(&table).await?, [(1, 0), (50, 1), (60, 0)]);
    let (name, parameters) = operation(&table).await?;
    assert_eq!(name, "MERGE");
    assert_eq!(parameters.get("predicate"), None);
    for description in ["mergePredicate", "matchedPredicates"] {
        let text = parameters[description].as_str().unwrap();
        assert!(text.contains("delivered"), "{description}: {text}");
    }
    Ok(())
}

#[tokio::test]
async fn rows_that_another_writer_adds_stop_the_operation() -> DeltaResult<()> {
    let table = table().await?;
    let added = table.clone().write(vec![rows(&[1])?]).await?;
    let error = table.delete().with_predicate(late(None)).await.unwrap_err();
    assert!(
        matches!(
            error,
            DeltaTableError::Transaction {
                source: TransactionError::CommitConflict(_)
            }
        ),
        "{error}"
    );
    assert_eq!(select(&added).await?, [(1, 0), (1, 0), (50, 0), (60, 0)]);
    Ok(())
}
