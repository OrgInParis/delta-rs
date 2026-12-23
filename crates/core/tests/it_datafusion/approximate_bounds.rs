//! The bounds that a table log holds for a DECIMAL, DOUBLE or REAL column can be approximate:
//! writers have rounded decimals to a 64-bit float, and left NaN out of the bounds. Such a
//! table must return the values of its data files, and no operation may lose or change a row.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{Array as _, ArrayRef, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use datafusion::prelude::{DataFrame, SessionContext};
use deltalake_core::arrow::compute::cast;
use deltalake_core::delta_datafusion::create_session;
use deltalake_core::{DeltaResult, DeltaTable};
use object_store::ObjectStoreExt as _;
use object_store::path::Path;
use rstest::rstest;
use serde_json::Value;

/// The values of `k` in one file, and the bounds that an earlier version wrote for them.
struct Case {
    data_type: DataType,
    values: &'static [&'static str],
    min: &'static str,
    max: &'static str,
}

const DECIMALS: &[Case] = &[
    // For a scale of 0 the bounds stopped at the 64-bit integers
    Case {
        data_type: DataType::Decimal128(20, 0),
        values: &["12345678901234567890", "99945678901234567890"],
        min: "9223372036854775807",
        max: "9223372036854775807",
    },
    Case {
        data_type: DataType::Decimal128(38, 0),
        values: &["12345678901234567890123456789012345678"],
        min: "9223372036854775807",
        max: "9223372036854775807",
    },
    Case {
        data_type: DataType::Decimal128(38, 0),
        values: &["-12345678901234567890123456789012345678"],
        min: "-9223372036854775808",
        max: "-9223372036854775808",
    },
    // Rounded up, down, to one of the values, and to a value outside the type
    Case {
        data_type: DataType::Decimal128(18, 0),
        values: &["123456789012345678", "123456789012345679"],
        min: "123456789012345680",
        max: "123456789012345680",
    },
    Case {
        data_type: DataType::Decimal128(18, 0),
        values: &["-123456789012345681", "-123456789012345679"],
        min: "-123456789012345680",
        max: "-123456789012345680",
    },
    Case {
        data_type: DataType::Decimal128(18, 0),
        values: &["123456789012345680", "123456789012345681"],
        min: "123456789012345680",
        max: "123456789012345680",
    },
    Case {
        data_type: DataType::Decimal128(18, 0),
        values: &["999999999999999999"],
        min: "1000000000000000000",
        max: "1000000000000000000",
    },
    Case {
        data_type: DataType::Decimal128(18, 2),
        values: &["1234567890123456.78", "1234567890123456.79"],
        min: "1234567890123456.8",
        max: "1234567890123456.8",
    },
    Case {
        data_type: DataType::Decimal128(38, 9),
        values: &["123456789.123456789"],
        min: "123456789.12345679",
        max: "123456789.12345679",
    },
];

const WITH_NAN: &[Case] = &[
    Case {
        data_type: DataType::Float64,
        values: &["10", "NaN"],
        min: "10.0",
        max: "10.0",
    },
    Case {
        data_type: DataType::Float32,
        values: &["10", "NaN"],
        min: "10.0",
        max: "10.0",
    },
];

#[derive(Clone, Copy, Debug)]
enum Log {
    Earlier,
    Current,
}

type Rows = Vec<(i64, String)>;

impl Case {
    fn column(&self, values: &[&str]) -> ArrayRef {
        cast(&StringArray::from(values.to_vec()), &self.data_type).unwrap()
    }

    /// The table `id`, `k` and `note`, with small values in one file and those of the case,
    /// whose ids start at 1, in another one.
    async fn table(&self, log: Log) -> DeltaResult<DeltaTable> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("k", self.data_type.clone(), true),
            Field::new("note", DataType::Utf8, true),
        ]));
        let batch = |ids: Vec<i64>, values: &[&str]| {
            let notes = StringArray::from(vec!["old"; ids.len()]);
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    self.column(values),
                    Arc::new(notes),
                ],
            )
        };
        let ids = (1..=self.values.len() as i64).collect();
        let table = DeltaTable::new_in_memory()
            .write(vec![batch(vec![100, 101], &["1", "2"])?])
            .await?
            .write(vec![batch(ids, self.values)?])
            .await?;
        match log {
            Log::Current => Ok(table),
            Log::Earlier => self.with_earlier_bounds(table).await,
        }
    }

    async fn with_earlier_bounds(&self, table: DeltaTable) -> DeltaResult<DeltaTable> {
        let store = table.log_store().object_store();
        let path = Path::from("_delta_log/00000000000000000001.json");
        let commit = store.get(&path).await?.bytes().await?;
        let mut actions: Vec<Value> = serde_json::Deserializer::from_slice(&commit)
            .into_iter()
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find_map(|action| action.get_mut("add"))
            .unwrap();
        let mut stats: Value = serde_json::from_str(add["stats"].as_str().unwrap())?;
        stats["minValues"]["k"] = serde_json::from_str(self.min)?;
        stats["maxValues"]["k"] = serde_json::from_str(self.max)?;
        add["stats"] = Value::String(stats.to_string());
        let lines: Vec<String> = actions.iter().map(Value::to_string).collect();
        store.put(&path, lines.join("\n").into()).await?;

        let mut table = DeltaTable::new(table.log_store());
        table.load().await?;
        Ok(table)
    }

    fn literal(&self, value: &str) -> String {
        let data_type = match &self.data_type {
            DataType::Decimal128(precision, scale) => format!("DECIMAL({precision}, {scale})"),
            DataType::Float64 => "DOUBLE".to_owned(),
            DataType::Float32 => "REAL".to_owned(),
            other => panic!("no SQL type for {other}"),
        };
        format!("CAST('{value}' AS {data_type})")
    }

    /// `values` with ids from `first`, as [`select`] returns them.
    fn rows(&self, first: i64, values: &[&str]) -> Rows {
        let text = cast(&self.column(values), &DataType::Utf8).unwrap();
        let text = text.as_string::<i32>().iter();
        (first..)
            .zip(text.map(|value| value.unwrap().to_owned()))
            .collect()
    }

    /// The rows of the whole table.
    fn all_rows(&self) -> Rows {
        let mut rows = self.rows(1, self.values);
        rows.extend(self.rows(100, &["1", "2"]));
        rows
    }
}

fn without(rows: &Rows, id: i64) -> Rows {
    rows.iter().filter(|row| row.0 != id).cloned().collect()
}

/// The `id` and `k` of the rows of `table` that satisfy `condition`.
async fn select(table: &DeltaTable, condition: &str) -> DeltaResult<Rows> {
    let session: SessionContext = create_session().into();
    table.update_datafusion_session(&session.state())?;
    session.register_table("target", table.table_provider().await?)?;
    let query = format!("SELECT id, k FROM target WHERE {condition} ORDER BY id");
    let mut rows = Vec::new();
    for batch in session.sql(&query).await?.collect().await? {
        let ids = batch.column(0).as_primitive::<Int64Type>();
        let values = cast(batch.column(1), &DataType::Utf8)?;
        let values = values.as_string::<i32>().iter();
        let values = values.map(|value| value.unwrap().to_owned());
        rows.extend(ids.values().iter().copied().zip(values));
    }
    Ok(rows)
}

/// The differences between the rows of tables and what is expected of them.
#[derive(Default)]
struct Differences(Vec<String>);

impl Differences {
    async fn check(
        &mut self,
        change: &str,
        table: &DeltaTable,
        condition: &str,
        expected: &Rows,
    ) -> DeltaResult<()> {
        let rows = select(table, condition).await?;
        if rows != *expected {
            self.0
                .push(format!("{change}, {condition}: {rows:?}, not {expected:?}"));
        }
        Ok(())
    }

    fn assert_none(self) {
        assert!(self.0.is_empty(), "{:#?}", self.0);
    }
}

#[rstest]
#[tokio::test]
async fn a_filter_returns_the_stored_values(
    #[values(Log::Earlier, Log::Current)] log: Log,
) -> DeltaResult<()> {
    let mut differences = Differences::default();
    for case in DECIMALS.iter().chain(WITH_NAN) {
        let query = case.data_type.to_string();
        let table = case.table(log).await?;
        let rows = case.rows(1, case.values);
        for condition in ["k IS NOT NULL AND id < 100", "k <> 3 AND id < 100"] {
            differences.check(&query, &table, condition, &rows).await?;
        }
    }
    for case in DECIMALS {
        let query = case.data_type.to_string();
        let table = case.table(log).await?;
        let rows = case.rows(1, case.values);
        for (value, row) in case.values.iter().zip(&rows) {
            let (id, value) = (row.0, case.literal(value));
            let row = vec![row.clone()];
            for condition in [
                format!("k = {value}"),
                format!("{value} = k"),
                format!("k IN ({value}, 3)"),
                format!("k BETWEEN {value} AND {value}"),
                format!("k IS NOT DISTINCT FROM {value}"),
                format!("k >= {value} AND id = {id}"),
                format!("k <= {value} AND id = {id}"),
                format!("NOT (k < {value} OR k > {value})"),
            ] {
                differences.check(&query, &table, &condition, &row).await?;
            }
            let others = without(&rows, id);
            for condition in [
                format!("k <> {value} AND id < 100"),
                format!("k NOT IN ({value}, 3) AND id < 100"),
                format!("k IS DISTINCT FROM {value} AND id < 100"),
                format!("(k < {value} OR k > {value}) AND id < 100"),
            ] {
                differences
                    .check(&query, &table, &condition, &others)
                    .await?;
            }
        }
    }
    differences.assert_none();
    Ok(())
}

#[rstest]
#[tokio::test]
async fn an_update_or_delete_keeps_the_other_values(
    #[values(Log::Earlier, Log::Current)] log: Log,
) -> DeltaResult<()> {
    let mut differences = Differences::default();
    for case in DECIMALS.iter().chain(WITH_NAN) {
        let all = case.all_rows();
        let mut changes = vec![
            ("id = 1 AND k IS NOT NULL".to_owned(), 1),
            ("id = 1 AND k <> 3".to_owned(), 1),
        ];
        // Whether a filter finds NaN depends on the statistics of the data files too
        if !case.data_type.is_floating() {
            let values = case.values.iter().map(|value| case.literal(value));
            changes.extend(values.map(|value| format!("k = {value}")).zip(1..));
        }
        for (condition, id) in changes {
            let update = format!("{}, update {condition}", case.data_type);
            let (table, _) = case
                .table(log)
                .await?
                .update()
                .with_predicate(condition.as_str())
                .with_update("note", "'new'")
                .await?;
            let changed = all.iter().filter(|row| row.0 == id).cloned().collect();
            differences.check(&update, &table, "true", &all).await?;
            differences
                .check(&update, &table, "note = 'new'", &changed)
                .await?;

            let delete = format!("{}, delete {condition}", case.data_type);
            let table = case.table(log).await?;
            let (table, _) = table.delete().with_predicate(condition.as_str()).await?;
            differences
                .check(&delete, &table, "true", &without(&all, id))
                .await?;
        }
    }
    differences.assert_none();
    Ok(())
}

/// The keys of the file are found, and a new key that equals its bounds is inserted.
#[rstest]
#[tokio::test]
async fn a_merge_finds_the_stored_keys(
    #[values(Log::Earlier, Log::Current)] log: Log,
) -> DeltaResult<()> {
    let mut differences = Differences::default();
    for case in DECIMALS {
        let bound = case.column(&[case.min]);
        let is_new = bound.is_valid(0) && !case.values.contains(&case.min);
        let mut merges = vec![(case.values, case.rows(1, case.values), case.all_rows())];
        if is_new {
            let inserted = case.rows(-1, &[case.min]);
            let all = [inserted.clone(), case.all_rows()].concat();
            merges.push((std::slice::from_ref(&case.min), inserted, all));
        }
        for (keys, changed, all) in merges {
            let schema = Schema::new(vec![Field::new("key", case.data_type.clone(), true)]);
            let source = RecordBatch::try_new(Arc::new(schema), vec![case.column(keys)])?;
            let source: DataFrame = SessionContext::new().read_batch(source)?;

            let merge = format!("{}, merge {keys:?}", case.data_type);
            let (table, _) = case
                .table(log)
                .await?
                .merge(source, "target.k = source.key")
                .with_target_alias("target")
                .with_source_alias("source")
                .when_matched_update(|update| update.update("note", "'new'"))?
                .when_not_matched_insert(|insert| {
                    insert
                        .set("id", "-1")
                        .set("k", "source.key")
                        .set("note", "'new'")
                })?
                .await?;
            differences.check(&merge, &table, "true", &all).await?;
            differences
                .check(&merge, &table, "note = 'new'", &changed)
                .await?;
        }
    }
    differences.assert_none();
    Ok(())
}
