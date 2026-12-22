//! Narrows a scan to the struct fields that a projection reads.
//!
//! DataFusion offers a projection to the scan below it through
//! `ExecutionPlan::try_swapping_with_projection`. If the projection reads only some fields of a
//! struct column, the scan is rebuilt with a read schema whose struct has these fields alone. The
//! expression adapter then casts the struct of each file to the narrower one, and the Parquet
//! reader decodes only the leaves that the cast keeps.
//!
//! The transform of the kernel passes fields that it does not name through, so it can run on a
//! narrower struct. Its input and output schemas are narrowed in the same way.
//!
//! Top-level columns keep their names, order and positions, so the projection does not change.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef, Fields, Schema};
use datafusion::common::{DataFusionError, Result, ScalarValue};
use datafusion::datasource::physical_plan::ParquetSource;
use datafusion::physical_expr::ScalarFunctionExpr;
use datafusion::physical_expr::expressions::{Column, Literal};
use datafusion::physical_plan::projection::ProjectionExpr;
use datafusion::physical_plan::{ExecutionPlan, PhysicalExpr};
use datafusion_datasource::TableSchema;
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::source::DataSourceExec;
use delta_kernel::schema::{DataType as KernelDataType, StructField, StructType};

use deltalake_kernel_executor::query::scan::expr_adapter::relax_schema_nested_nullability;

use super::plan::KernelScanPlan;

/// DataFusion's struct field access.
const GET_FIELD: &str = "get_field";

/// What a projection reads of a column or of a struct field: all of it, or the named fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FieldAccess {
    Whole,
    Fields(BTreeMap<String, FieldAccess>),
}

impl FieldAccess {
    /// Record a read of the field at `path`. An empty path reads the whole value, which includes
    /// all of its fields.
    fn record(&mut self, path: &[&str]) {
        match path.split_first() {
            None => *self = Self::Whole,
            Some((head, rest)) => {
                if let Self::Fields(children) = self {
                    children
                        .entry((*head).to_owned())
                        .or_insert_with(|| Self::Fields(BTreeMap::new()))
                        .record(rest);
                }
            }
        }
    }
}

/// The columns that a projection reads, by name.
pub(crate) type ColumnAccess = BTreeMap<String, FieldAccess>;

/// What `expressions` read of `input`, or `None` if they read each column as a whole.
pub(crate) fn access_of(expressions: &[ProjectionExpr], input: &Schema) -> Option<ColumnAccess> {
    let mut access = ColumnAccess::new();
    for projection in expressions {
        collect(&projection.expr, input, &mut access);
    }
    access
        .values()
        .any(|column| matches!(column, FieldAccess::Fields(_)))
        .then_some(access)
}

fn collect(expr: &Arc<dyn PhysicalExpr>, input: &Schema, access: &mut ColumnAccess) {
    if let Some(column) = expr.downcast_ref::<Column>() {
        record(access, input, column, &[]);
    } else if let Some((column, path)) = accessed_field(expr) {
        record(access, input, column, &path);
    } else {
        for child in expr.children() {
            collect(child, input, access);
        }
    }
}

fn record(access: &mut ColumnAccess, input: &Schema, column: &Column, path: &[&str]) {
    let Some(field) = input.fields().get(column.index()) else {
        return;
    };
    access
        .entry(field.name().clone())
        .or_insert_with(|| FieldAccess::Fields(BTreeMap::new()))
        .record(path);
}

/// The column whose field `expr` accesses, with the names on the path to the field. `None` if `expr`
/// is another expression.
fn accessed_field(expr: &Arc<dyn PhysicalExpr>) -> Option<(&Column, Vec<&str>)> {
    let function = expr.downcast_ref::<ScalarFunctionExpr>()?;
    if function.name() != GET_FIELD {
        return None;
    }
    let (base, names) = function.args().split_first()?;
    let names = names
        .iter()
        .map(literal_name)
        .collect::<Option<Vec<&str>>>()?;
    let (column, mut path) = match base.downcast_ref::<Column>() {
        Some(column) => (column, Vec::new()),
        None => accessed_field(base)?,
    };
    path.extend(names);
    Some((column, path))
}

fn literal_name(expr: &Arc<dyn PhysicalExpr>) -> Option<&str> {
    match expr.downcast_ref::<Literal>()?.value() {
        ScalarValue::Utf8(Some(name))
        | ScalarValue::LargeUtf8(Some(name))
        | ScalarValue::Utf8View(Some(name)) => Some(name),
        _ => None,
    }
}

/// `schema` with only the accessed fields in each struct column.
///
/// A column that `access` does not name, or reads as a whole, keeps its type.
pub(crate) fn narrow_arrow_schema(schema: &Schema, access: &ColumnAccess) -> Schema {
    let fields: Vec<FieldRef> = schema
        .fields()
        .iter()
        .map(|field| match access.get(field.name()) {
            Some(column) => narrow_arrow_field(field, column)
                .map(Arc::new)
                .unwrap_or_else(|| Arc::clone(field)),
            None => Arc::clone(field),
        })
        .collect();
    Schema::new_with_metadata(fields, schema.metadata().clone())
}

fn narrow_arrow_field(field: &Field, access: &FieldAccess) -> Option<Field> {
    let FieldAccess::Fields(children) = access else {
        return None;
    };
    let DataType::Struct(fields) = field.data_type() else {
        return None;
    };
    let kept: Vec<FieldRef> = fields
        .iter()
        .filter_map(|inner| {
            let access = children.get(inner.name().as_str())?;
            Some(
                narrow_arrow_field(inner, access)
                    .map(Arc::new)
                    .unwrap_or_else(|| Arc::clone(inner)),
            )
        })
        .collect();
    // Without any known field, the struct stays whole. The reader needs one leaf for the nulls.
    if kept.is_empty() {
        return None;
    }
    let narrowed = DataType::Struct(Fields::from(kept));
    (&narrowed != field.data_type()).then(|| field.clone().with_data_type(narrowed))
}

/// [`narrow_arrow_schema`] for the kernel schemas of the transform.
pub(crate) fn narrow_kernel_schema(
    schema: &StructType,
    access: &ColumnAccess,
) -> Result<StructType> {
    let fields = schema
        .fields()
        .map(|field| match access.get(field.name().as_str()) {
            Some(column) => narrow_kernel_field(field, column)
                .map(|narrowed| narrowed.unwrap_or_else(|| field.clone())),
            None => Ok(field.clone()),
        })
        .collect::<Result<Vec<StructField>>>()?;
    StructType::try_new(fields).map_err(kernel_error)
}

fn narrow_kernel_field(field: &StructField, access: &FieldAccess) -> Result<Option<StructField>> {
    let FieldAccess::Fields(children) = access else {
        return Ok(None);
    };
    let KernelDataType::Struct(inner) = field.data_type() else {
        return Ok(None);
    };
    let kept = inner
        .fields()
        .filter_map(|nested| {
            let access = children.get(nested.name().as_str())?;
            Some(
                narrow_kernel_field(nested, access)
                    .map(|narrowed| narrowed.unwrap_or_else(|| nested.clone())),
            )
        })
        .collect::<Result<Vec<StructField>>>()?;
    if kept.is_empty() {
        return Ok(None);
    }
    let narrowed = StructType::try_new(kept).map_err(kernel_error)?;
    Ok(Some(
        StructField::new(
            field.name().clone(),
            KernelDataType::Struct(Box::new(narrowed)),
            field.is_nullable(),
        )
        .with_metadata(
            field
                .metadata
                .iter()
                .map(|(key, value)| (key.clone(), value.clone())),
        ),
    ))
}

fn kernel_error(error: delta_kernel::KernelError) -> DataFusionError {
    DataFusionError::External(Box::new(error))
}

/// `input` with the read schema of the narrowed `plan`. `None` if it is not a single Parquet
/// source, as in a scan of several object stores.
pub(crate) fn narrowed_parquet_input(
    input: &Arc<dyn ExecutionPlan>,
    plan: &KernelScanPlan,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some(source_exec) = input.downcast_ref::<DataSourceExec>() else {
        return Ok(None);
    };
    let Some((config, parquet)) = source_exec.downcast_to_file_source::<ParquetSource>() else {
        return Ok(None);
    };
    // Delta checks non-null nested fields when it writes. The files need not repeat it, so the
    // read schema relaxes it here as in `get_read_plan`.
    let read_schema = Arc::new(relax_schema_nested_nullability(&plan.parquet_read_schema));
    let schema = parquet.table_schema();
    let schema = TableSchema::builder(read_schema)
        .with_table_partition_cols(schema.table_partition_cols().clone())
        .with_virtual_columns(schema.virtual_columns().clone())
        .build();
    let source = with_table_schema(parquet, schema, parquet.filter());
    let config = FileScanConfigBuilder::from(config.clone())
        .with_source(Arc::new(source))
        .build();
    Ok(Some(DataSourceExec::from_data_source(config)))
}

/// `source` over another table schema and predicate, with the same options and reader factory.
/// It projects all columns of the schema, as the scan builds it.
pub(super) fn with_table_schema(
    source: &ParquetSource,
    schema: TableSchema,
    predicate: Option<Arc<dyn PhysicalExpr>>,
) -> ParquetSource {
    let options = source.table_parquet_options();
    let mut rebuilt = ParquetSource::new(schema).with_table_parquet_options(options.clone());
    if let Some(hint) = options.global.metadata_size_hint {
        rebuilt = rebuilt.with_metadata_size_hint(hint);
    }
    if let Some(factory) = source.parquet_file_reader_factory() {
        rebuilt = rebuilt.with_parquet_file_reader_factory(Arc::clone(factory));
    }
    if let Some(predicate) = predicate {
        rebuilt = rebuilt.with_predicate(predicate);
    }
    rebuilt
}

#[cfg(test)]
mod tests {
    use super::*;

    fn person() -> Schema {
        Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "properties",
                DataType::Struct(Fields::from(vec![
                    Field::new("name", DataType::Utf8, true),
                    Field::new("age", DataType::Int64, true),
                    Field::new(
                        "address",
                        DataType::Struct(Fields::from(vec![
                            Field::new("city", DataType::Utf8, true),
                            Field::new("zip", DataType::Utf8, true),
                        ])),
                        true,
                    ),
                ])),
                false,
            ),
        ])
    }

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

    #[test]
    fn a_struct_is_pruned_to_the_fields_read() {
        let narrowed = narrow_arrow_schema(&person(), &access(&[&["name"], &["address", "city"]]));
        let DataType::Struct(fields) = narrowed.field(1).data_type() else {
            panic!("properties stays a struct");
        };
        let names: Vec<&str> = fields.iter().map(|field| field.name().as_str()).collect();
        assert_eq!(names, vec!["name", "address"]);
        let DataType::Struct(address) = fields[1].data_type() else {
            panic!("address stays a struct");
        };
        assert_eq!(address.len(), 1);
        assert_eq!(address[0].name(), "city");
        assert_eq!(
            narrowed.field(0),
            person().field(0),
            "an unnamed column is untouched"
        );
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
}
