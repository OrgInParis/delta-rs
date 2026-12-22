use datafusion::arrow::array::{
    Array, ArrayRef, BooleanArray, RecordBatch, StringArray, StructArray, new_null_array,
};
use datafusion::arrow::buffer::NullBuffer;
use datafusion::config::ConfigOptions;
use datafusion::functions::core::get_field;
use datafusion::physical_expr::expressions::{IsNullExpr, lit};
use rstest::rstest;

use super::*;

fn long(name: &str) -> Field {
    Field::new(name, DataType::Int64, true)
}

fn text(name: &str) -> Field {
    Field::new(name, DataType::Utf8, true)
}

fn struct_of(name: &str, fields: Vec<Field>) -> Field {
    Field::new(name, DataType::Struct(fields.into()), true)
}

fn schema(fields: Vec<Field>) -> SchemaRef {
    Arc::new(Schema::new(fields))
}

/// `person { name, address { city } }` with the rows Ada from Paris, a person without data, and
/// Cleo without an address.
fn file() -> RecordBatch {
    let city = StringArray::from(vec![Some("Paris"), None, None]);
    let address = StructArray::new(
        vec![text("city")].into(),
        vec![Arc::new(city)],
        Some(NullBuffer::from(vec![true, true, false])),
    );
    let name = StringArray::from(vec![Some("Ada"), None, Some("Cleo")]);
    let person = StructArray::new(
        vec![text("name"), struct_of("address", vec![text("city")])].into(),
        vec![Arc::new(name), Arc::new(address)],
        Some(NullBuffer::from(vec![true, false, true])),
    );
    let person: ArrayRef = Arc::new(person);
    RecordBatch::try_from_iter_with_nullable([("person", person, true)]).unwrap()
}

fn column(name: &str, index: usize) -> Arc<dyn PhysicalExpr> {
    Arc::new(Column::new(name, index))
}

/// The value of `expr` for the rows of [`file`], if `requested` is the table's schema.
fn evaluate(requested: &SchemaRef, expr: Arc<dyn PhysicalExpr>) -> (String, ArrayRef) {
    let file = file();
    let adapter = AbsentFieldsAdapter::try_new(Arc::clone(requested), file.schema()).unwrap();
    let adapted = adapter.rewrite(expr).unwrap();
    let value = adapted.evaluate(&file).unwrap();
    let value = value.into_array(file.num_rows()).unwrap();
    (adapted.to_string(), value)
}

fn field_of(
    requested: &SchemaRef,
    source: Arc<dyn PhysicalExpr>,
    names: &[&str],
) -> Arc<dyn PhysicalExpr> {
    let names = names.iter().map(|name| lit(*name));
    let args = std::iter::once(source).chain(names).collect();
    let options = Arc::new(ConfigOptions::default());
    Arc::new(ScalarFunctionExpr::try_new(get_field(), args, requested, options).unwrap())
}

#[test]
fn a_struct_without_a_field_of_the_file_keeps_its_nulls() {
    let requested = schema(vec![struct_of("person", vec![long("age")])]);
    let (_, value) = evaluate(&requested, column("person", 0));
    let expected = StructArray::new(
        vec![long("age")].into(),
        vec![new_null_array(&DataType::Int64, 3)],
        Some(NullBuffer::from(vec![true, false, true])),
    );
    assert_eq!(value.as_ref(), &expected as &dyn Array);
}

#[test]
fn a_nested_struct_is_extended_where_it_has_no_field_of_the_file() {
    let address = struct_of("address", vec![long("zip")]);
    let requested = schema(vec![struct_of("person", vec![address, text("name")])]);
    let (_, value) = evaluate(&requested, column("person", 0));
    let address = StructArray::new(
        vec![long("zip")].into(),
        vec![new_null_array(&DataType::Int64, 3)],
        Some(NullBuffer::from(vec![true, false, false])),
    );
    let name = StringArray::from(vec![Some("Ada"), None, Some("Cleo")]);
    let expected = StructArray::new(
        vec![struct_of("address", vec![long("zip")]), text("name")].into(),
        vec![Arc::new(address), Arc::new(name)],
        Some(NullBuffer::from(vec![true, false, true])),
    );
    assert_eq!(value.as_ref(), &expected as &dyn Array);
}

/// A row filter on a field needs the field of the file's own column.
#[rstest]
#[case::absent(&["age"], "NULL IS NULL", [true, true, true])]
#[case::absent_in_a_nested_struct(&["address", "zip"], "NULL IS NULL", [true, true, true])]
fn the_field_of_a_column_is_no_field_of_a_cast(
    #[case] path: &[&str],
    #[case] adapted: &str,
    #[case] expected: [bool; 3],
) {
    let address = struct_of("address", vec![long("zip")]);
    let requested = schema(vec![struct_of("person", vec![address, long("age")])]);
    let field = field_of(&requested, column("person", 0), path);
    let (text, value) = evaluate(&requested, Arc::new(IsNullExpr::new(field)));
    assert_eq!(text, adapted);
    let expected = BooleanArray::from(expected.to_vec());
    assert_eq!(value.as_ref(), &expected as &dyn Array);
}

/// The statistics of a row group can only decide about the column itself.
#[test]
fn a_column_of_an_unchanged_type_gets_no_cast() {
    let table = schema(vec![long("id"), struct_of("person", vec![long("age")])]);
    let file = schema(vec![long("id"), struct_of("person", vec![text("name")])]);
    let adapter = AbsentFieldsAdapter::try_new(table, file).unwrap();
    let adapted = adapter.rewrite(column("id", 0)).unwrap();
    assert_eq!(adapted.to_string(), "id@0");
}
