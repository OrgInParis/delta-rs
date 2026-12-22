//! The fields that a projection reads, and the scans that read no others.

use arrow_cast::pretty::pretty_format_batches;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{TreeNode as _, TreeNodeRecursion};
use datafusion::physical_expr::expressions::IsNullExpr;
use datafusion::physical_plan::collect;
use datafusion::prelude::{SessionConfig, SessionContext};
use delta_kernel::schema::{ColumnMetadataKey, MetadataValue};
use rstest::rstest;

use super::super::exec::DeltaScanExec;
use super::*;
use crate::DeltaTable;
use crate::operations::write::SchemaMode;
use crate::test_utils::other_process::transported;

fn person() -> Schema {
    let address = DataType::Struct(Fields::from(vec![
        Field::new("city", DataType::Utf8, true),
        Field::new("zip", DataType::Utf8, true),
    ]));
    let properties = DataType::Struct(Fields::from(vec![
        Field::new("name", DataType::Utf8, true),
        Field::new("age", DataType::Int64, true),
        Field::new("address", address, true),
    ]));
    Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("properties", properties, false),
    ])
}

/// The access to the fields of `properties` at `paths`.
fn access(paths: &[&[&str]]) -> ColumnAccess {
    let mut access = ColumnAccess::new();
    for path in paths {
        access
            .entry("properties".to_owned())
            .or_insert_with(|| FieldAccess::Fields(BTreeMap::new()))
            .record(path);
    }
    access
}

/// The leaves of the column `properties`, as `address.city`.
fn leaves(schema: &Schema) -> Vec<String> {
    fn collect(field: &Field, path: &str, leaves: &mut Vec<String>) {
        match field.data_type() {
            DataType::Struct(fields) => fields
                .iter()
                .for_each(|inner| collect(inner, &format!("{path}.{}", inner.name()), leaves)),
            _ => leaves.push(path.trim_start_matches('.').to_owned()),
        }
    }
    let mut leaves = Vec::new();
    collect(
        schema.field_with_name("properties").unwrap(),
        "",
        &mut leaves,
    );
    leaves
}

mod expressions {
    use super::*;

    fn column(name: &str, index: usize) -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new(name, index))
    }

    fn call(
        function: Arc<datafusion::logical_expr::ScalarUDF>,
        args: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Arc<dyn PhysicalExpr> {
        let options = Arc::new(ConfigOptions::default());
        Arc::new(ScalarFunctionExpr::try_new(function, args, &person(), options).unwrap())
    }

    /// `base[names[0]][names[1]]...` as one call of the function.
    fn field(base: Arc<dyn PhysicalExpr>, names: Vec<ScalarValue>) -> Arc<dyn PhysicalExpr> {
        let names = names
            .into_iter()
            .map(|name| Arc::new(Literal::new(name)) as Arc<dyn PhysicalExpr>);
        call(
            datafusion::functions::core::get_field(),
            std::iter::once(base).chain(names).collect(),
        )
    }

    fn properties() -> Arc<dyn PhysicalExpr> {
        column("properties", 1)
    }

    fn source() -> ParquetSource {
        ParquetSource::new(TableSchema::from(Arc::new(person())))
    }

    fn read_with(
        source: ParquetSource,
        expressions: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Option<ColumnAccess> {
        let expressions: Vec<_> = expressions
            .into_iter()
            .map(|expression| ProjectionExpr::new(expression, "value"))
            .collect();
        access_of(&expressions, &person(), &source)
    }

    fn read(expressions: Vec<Arc<dyn PhysicalExpr>>) -> Option<ColumnAccess> {
        read_with(source(), expressions)
    }

    #[test]
    fn a_field_can_be_named_in_one_call_or_in_several() {
        let one_call = field(properties(), vec!["address".into(), "city".into()]);
        let address = field(
            properties(),
            vec![ScalarValue::LargeUtf8(Some("address".into()))],
        );
        let two_calls = field(address, vec![ScalarValue::Utf8View(Some("city".into()))]);
        for expression in [one_call, two_calls] {
            assert_eq!(
                read(vec![expression]),
                Some(access(&[&["address", "city"]]))
            );
        }
    }

    #[test]
    fn a_column_counts_by_its_position() {
        let renamed_field = || field(column("p", 1), vec!["name".into()]);
        assert_eq!(read(vec![renamed_field()]), Some(access(&[&["name"]])));
        let unknown = [ProjectionExpr::new(renamed_field(), "value")];
        let one_column = Schema::new(vec![person().field(0).clone()]);
        assert_eq!(access_of(&unknown, &one_column, &source()), None);
    }

    #[test]
    fn the_fields_of_all_expressions_are_read() {
        let name = field(properties(), vec!["name".into()]);
        let city = field(properties(), vec!["address".into(), "city".into()]);
        let upper = call(datafusion::functions::string::upper(), vec![name]);
        let mut expected = access(&[&["name"], &["address", "city"]]);
        expected.insert("id".to_owned(), FieldAccess::Whole);
        assert_eq!(read(vec![upper, column("id", 0), city]), Some(expected));
    }

    #[test]
    fn the_fields_of_the_filter_are_read_too() {
        let name = || field(properties(), vec!["name".into()]);
        let city = field(properties(), vec!["address".into(), "city".into()]);
        let filter = call(
            datafusion::functions::string::contains(),
            vec![name(), city],
        );
        let filtered = || source().with_predicate(Arc::clone(&filter));
        assert_eq!(
            read_with(filtered(), vec![name()]),
            Some(access(&[&["name"], &["address", "city"]]))
        );
        assert_eq!(read_with(filtered(), vec![properties()]), None);
        let whole = Arc::new(IsNullExpr::new(properties()));
        assert_eq!(
            read_with(source().with_predicate(whole), vec![name()]),
            None
        );
    }

    #[test]
    fn a_projection_of_whole_columns_narrows_nothing() {
        assert_eq!(read(vec![]), None);
        assert_eq!(read(vec![column("id", 0), properties()]), None);
        let name = field(properties(), vec!["name".into()]);
        assert_eq!(read(vec![name.clone(), properties()]), None);
        assert_eq!(read(vec![properties(), name]), None);
    }

    #[test]
    fn a_field_whose_name_is_not_a_text_needs_the_whole_column() {
        let base = datafusion::functions::core::get_field();
        let named = field(properties(), vec!["name".into()]);
        let function = named.downcast_ref::<ScalarFunctionExpr>().unwrap();
        for name in [
            column("name", 0),
            Arc::new(Literal::new(ScalarValue::Utf8(None))),
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
        ] {
            let expression = ScalarFunctionExpr::new(
                GET_FIELD,
                Arc::clone(&base),
                vec![properties(), name],
                Arc::clone(function.return_field(&person()).as_ref().unwrap()),
                Arc::new(ConfigOptions::default()),
            );
            assert_eq!(read(vec![Arc::new(expression)]), None);
        }
    }
}

mod schemas {
    use super::*;

    #[test]
    fn a_struct_is_pruned_to_the_fields_read() {
        let access = access(&[&["name"], &["address", "city"]]);
        let narrowed = narrow_arrow_schema(&person(), &access);
        assert_eq!(leaves(&narrowed), ["name", "address.city"]);
        assert_eq!(narrowed.field(0), person().field(0));
        assert!(!narrowed.field(1).is_nullable());
    }

    #[test]
    fn a_whole_read_and_an_unknown_field_keep_the_struct() {
        let mut whole = ColumnAccess::new();
        whole.insert("properties".to_owned(), FieldAccess::Whole);
        assert_eq!(narrow_arrow_schema(&person(), &whole), person());
        assert_eq!(
            narrow_arrow_schema(&person(), &access(&[&["missing"]])),
            person()
        );
        let fields = FieldAccess::Fields(BTreeMap::from([("x".to_owned(), FieldAccess::Whole)]));
        let of_a_number = ColumnAccess::from([("id".to_owned(), fields)]);
        assert_eq!(narrow_arrow_schema(&person(), &of_a_number), person());
    }

    #[test]
    fn a_whole_read_absorbs_a_field_read() {
        let mut field = FieldAccess::Fields(BTreeMap::new());
        field.record(&["name"]);
        field.record(&[]);
        assert_eq!(field, FieldAccess::Whole);
        field.record(&["age"]);
        assert_eq!(field, FieldAccess::Whole);
    }

    /// A field of a kernel schema with its ID for column mapping.
    fn numbered(field: StructField, id: i64) -> StructField {
        let key = ColumnMetadataKey::ColumnMappingId.as_ref().to_owned();
        field.with_metadata([(key, MetadataValue::Number(id))])
    }

    #[test]
    fn a_kernel_schema_keeps_the_rest_of_each_field() {
        let text =
            |name: &str, id| numbered(StructField::nullable(name, KernelDataType::STRING), id);
        let struct_of = |fields: Vec<StructField>| StructType::try_new(fields).unwrap();
        let id = numbered(StructField::not_null("id", KernelDataType::INTEGER), 1);
        let person = |address: Vec<StructField>, rest: Vec<StructField>| {
            let address = numbered(StructField::nullable("address", struct_of(address)), 3);
            let fields = std::iter::once(address).chain(rest).collect();
            let properties = numbered(StructField::not_null("properties", struct_of(fields)), 2);
            struct_of(vec![id.clone(), properties])
        };
        let whole = person(vec![text("city", 4), text("zip", 5)], vec![text("name", 6)]);

        let narrowed = |paths: &[&[&str]]| narrow_kernel_schema(&whole, &access(paths)).unwrap();

        assert_eq!(
            narrowed(&[&["address", "zip"]]),
            person(vec![text("zip", 5)], vec![])
        );
        assert_eq!(
            narrowed(&[&["address"], &["name"]]),
            person(vec![text("city", 4), text("zip", 5)], vec![text("name", 6)])
        );
        assert_eq!(narrowed(&[&["missing"]]), whole);
        assert_eq!(
            narrowed(&[&["address", "missing"]]),
            person(vec![text("city", 4), text("zip", 5)], vec![])
        );
        let fields = FieldAccess::Fields(BTreeMap::from([("x".to_owned(), FieldAccess::Whole)]));
        let of_a_number = ColumnAccess::from([("id".to_owned(), fields)]);
        assert_eq!(narrow_kernel_schema(&whole, &of_a_number).unwrap(), whole);
    }
}

mod scans {
    use super::*;

    /// | id | name | age | address      |
    /// |----|------|-----|--------------|
    /// | 1  | Ada  | 30  | Paris, 75001 |
    /// | 2  | Bob  | 40  | null         |
    /// | 3  | null | 50  | null, 13001  |
    const PEOPLE: &str =
        "SELECT id, named_struct('name', name, 'age', age, 'address', address) AS properties
        FROM (VALUES
            (1, 'Ada', 30, named_struct('city', 'Paris', 'zip', '75001')),
            (2, 'Bob', 40, NULL),
            (3, NULL, 50, named_struct('city', NULL, 'zip', '13001'))
        ) AS people(id, name, age, address)";

    /// A table with one file for each query in `files`.
    async fn table(files: &[&str]) -> DeltaTable {
        let context = SessionContext::new();
        let mut table = DeltaTable::new_in_memory();
        for rows in files {
            let rows = context.sql(rows).await.unwrap().collect().await.unwrap();
            let write = table.write(rows).with_schema_mode(SchemaMode::Merge);
            table = write.await.unwrap();
        }
        table
    }

    /// A session with the table `t`, which has one file for each query in `files`.
    async fn session(config: SessionConfig, files: &[&str]) -> SessionContext {
        let provider = table(files).await.table_provider().await.unwrap();
        let context = SessionContext::new_with_config(config);
        context.register_table("t", provider).unwrap();
        context
    }

    /// With several partitions, the optimizer puts a `RepartitionExec` between the scan of a small
    /// table and its source. Such a scan stays as it is.
    fn one_partition() -> SessionConfig {
        SessionConfig::new().with_target_partitions(1)
    }

    /// The table schemas of the Parquet sources in `plan`.
    fn parquet_schemas(plan: &Arc<dyn ExecutionPlan>) -> Vec<Schema> {
        let mut schemas = Vec::new();
        plan.apply(|node| {
            if let Some((_, parquet)) = parquet_input(node) {
                schemas.push(parquet.table_schema().file_schema().as_ref().clone());
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        schemas
    }

    /// The schemas that the Delta scan in `plan` declares for its rows.
    fn declared_schemas(plan: &Arc<dyn ExecutionPlan>) -> Vec<Schema> {
        let mut schemas = Vec::new();
        plan.apply(|node| {
            if let Some(scan) = node.downcast_ref::<DeltaScanExec>() {
                let contract = &scan.scan_plan.contract;
                for schema in [
                    &contract.scan_schema,
                    &contract.result_schema,
                    &contract.output_schema,
                ] {
                    schemas.push(schema.as_ref().clone());
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        schemas
    }

    /// Runs `sql` here and in another process. Returns the leaves of `properties` that the scan
    /// reads, and the rows as text.
    async fn run(context: &SessionContext, sql: &str) -> (Vec<String>, Vec<String>) {
        let plan = context.sql(sql).await.unwrap();
        let plan = plan.create_physical_plan().await.unwrap();
        let received = transported(Arc::clone(&plan), context).unwrap();
        let [schema] = parquet_schemas(&plan).try_into().unwrap();
        assert_eq!(parquet_schemas(&received), [schema.clone()]);
        let declared = declared_schemas(&plan);
        assert_eq!(declared.len(), 3);
        for declared in declared {
            // A column that only the filter reads is not in the result.
            if declared.field_with_name("properties").is_ok() {
                assert_eq!(leaves(&declared), leaves(&schema));
            }
        }

        let rows = collect(plan, context.task_ctx()).await.unwrap();
        assert_eq!(collect(received, context.task_ctx()).await.unwrap(), rows);
        let table = pretty_format_batches(&rows).unwrap().to_string();
        let rows = table.lines().filter(|line| line.starts_with('|')).skip(1);
        (leaves(&schema), rows.map(str::to_owned).collect())
    }

    #[rstest]
    #[case::one_field(
        "SELECT id, properties['name'] AS value FROM t ORDER BY id",
        &["name"],
        &["| 1  | Ada   |", "| 2  | Bob   |", "| 3  |       |"]
    )]
    #[case::field_of_a_field(
        "SELECT id, properties['address']['zip'] AS value FROM t ORDER BY id",
        &["address.zip"],
        &["| 1  | 75001 |", "| 2  |       |", "| 3  | 13001 |"]
    )]
    #[case::whole_column(
        "SELECT id, properties['name'] AS value, properties AS p FROM t WHERE id = 1",
        &["name", "age", "address.city", "address.zip"],
        &["| 1  | Ada   | {name: Ada, age: 30, address: {city: Paris, zip: 75001}} |"]
    )]
    #[case::filter_on_another_field(
        "SELECT id, properties['name'] AS value FROM t WHERE properties['age'] > 35 ORDER BY id",
        &["name", "age"],
        &["| 2  | Bob   |", "| 3  |       |"]
    )]
    #[case::filter_on_the_struct(
        "SELECT id, properties['name'] AS value FROM t WHERE properties['address'] IS NULL",
        &["name", "address.city", "address.zip"],
        &["| 2  | Bob   |"]
    )]
    #[tokio::test]
    async fn a_scan_reads_the_fields_of_its_projection_and_filters(
        #[case] sql: &str,
        #[case] fields: &[&str],
        #[case] rows: &[&str],
        #[values(false, true)] pushdown_filters: bool,
    ) {
        let mut config = one_partition();
        config.options_mut().execution.parquet.pushdown_filters = pushdown_filters;
        let context = session(config, &[PEOPLE]).await;
        let (scanned, result) = run(&context, sql).await;
        assert_eq!(result, rows);
        assert_eq!(scanned, fields);
    }

    #[tokio::test]
    async fn a_scan_with_row_offsets_reads_whole_structs() {
        let provider = table(&[PEOPLE]).await.table_provider();
        let provider = provider.with_row_offset_column("offset").await.unwrap();
        let context = SessionContext::new_with_config(one_partition());
        context.register_table("t", provider).unwrap();
        let sql = r#"SELECT "offset", properties['name'] AS value FROM t WHERE id > 1 ORDER BY id"#;
        let (scanned, result) = run(&context, sql).await;
        assert_eq!(result, ["| 1      | Bob   |", "| 2      |       |"]);
        assert_eq!(scanned, ["name", "age", "address.city", "address.zip"]);
    }

    /// The first file is older than the field `age`.
    #[rstest]
    #[case::projection(
        "SELECT id, properties['age'] AS age FROM t ORDER BY id",
        &["age"],
        &["| 1  |     |", "| 2  | 30  |", "| 3  | 40  |", "| 4  |     |"]
    )]
    #[case::filter(
        "SELECT id FROM t WHERE properties['age'] > 35",
        &["age"],
        &["| 3  |"]
    )]
    #[case::filter_for_the_absent_field(
        "SELECT id FROM t WHERE properties['age'] IS NULL ORDER BY id",
        &["age"],
        &["| 1  |", "| 4  |"]
    )]
    #[case::filter_on_another_field(
        "SELECT id, properties['name'] AS name FROM t WHERE properties['age'] IS NULL ORDER BY id",
        &["name", "age"],
        &["| 1  | Ada  |", "| 4  | Dan  |"]
    )]
    #[tokio::test]
    async fn a_file_can_lack_the_fields_that_are_read(
        #[case] sql: &str,
        #[case] fields: &[&str],
        #[case] rows: &[&str],
    ) {
        let older = "SELECT 1 AS id, named_struct('name', 'Ada') AS properties";
        let newer = "SELECT id, named_struct('name', name, 'age', age) AS properties
            FROM (VALUES (2, 'Bob', 30), (3, 'Cleo', 40), (4, 'Dan', NULL)) AS people(id, name, age)";
        let context = session(one_partition(), &[older, newer]).await;
        let (scanned, result) = run(&context, sql).await;
        assert_eq!(result, rows);
        assert_eq!(scanned, fields);
    }

    /// The bytes that the Parquet sources of `sql` fetch.
    async fn bytes_scanned(context: &SessionContext, sql: &str) -> usize {
        let plan = context.sql(sql).await.unwrap();
        let plan = plan.create_physical_plan().await.unwrap();
        collect(Arc::clone(&plan), context.task_ctx())
            .await
            .unwrap();
        let mut bytes = 0;
        plan.apply(|node| {
            if parquet_input(node).is_some() {
                let metrics = node.metrics().unwrap();
                bytes += metrics.sum_by_name("bytes_scanned").unwrap().as_usize();
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        bytes
    }

    #[tokio::test]
    async fn a_scan_fetches_only_the_fields_it_reads() {
        let rows = "SELECT named_struct('even', value % 2 = 0, 'key', uuid()) AS properties
            FROM generate_series(1, 1000)";
        let context = session(one_partition(), &[rows]).await;
        // A UUID has 122 random bits, which no encoding makes shorter.
        let of_keys = 1000 * 122 / 8;
        let one_field = bytes_scanned(&context, "SELECT properties['even'] FROM t").await;
        assert!(one_field < of_keys / 2, "{one_field}");
        let whole = bytes_scanned(&context, "SELECT properties FROM t").await;
        assert!(whole > of_keys, "{whole}");
    }
}
