//! Reads a struct column of which the file has no requested field.
//!
//! A file can lack fields of the table, for example because they are newer than the file.
//! DataFusion's default adapter fills them with NULLs. In a struct it does this only if the file
//! has another requested field, because the reader needs one field to tell which structs are NULL.
//! A scan that requests the new fields alone would fail.
//!
//! [`AbsentFieldsAdapter`] also requests the first field that the file has in such a struct, and
//! casts the result to the requested type.

use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use datafusion::common::Result;
use datafusion::common::tree_node::{
    Transformed, TransformedResult as _, TreeNode as _, TreeNodeRecursion,
};
use datafusion::functions::core::getfield::GetFieldFunc;
use datafusion::physical_expr::expressions::{CastExpr, Column};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion_physical_expr_adapter::{DefaultPhysicalExprAdapter, PhysicalExprAdapter};

/// A [`PhysicalExprAdapter`] that extends the structs without a field of the file, then runs
/// DataFusion's default adapter.
#[derive(Debug)]
pub(super) struct AbsentFieldsAdapter {
    /// The requested schema.
    logical: SchemaRef,
    /// `logical` with a field of the file in each struct that has none.
    extended: SchemaRef,
    inner: DefaultPhysicalExprAdapter,
}

impl AbsentFieldsAdapter {
    /// The adapter for one file, or `None` if the file has a field of each requested struct.
    pub(super) fn try_new(logical: SchemaRef, physical: SchemaRef) -> Option<Self> {
        let extended = Arc::new(Schema::new_with_metadata(
            extend_fields(logical.fields(), physical.fields())?,
            logical.metadata().clone(),
        ));
        Some(Self {
            inner: DefaultPhysicalExprAdapter::new(Arc::clone(&extended), physical),
            logical,
            extended,
        })
    }

    /// `expr` with its requested type, if it is a column of an extended type.
    fn cast_to_requested(
        &self,
        expr: Arc<dyn PhysicalExpr>,
    ) -> Result<Transformed<Arc<dyn PhysicalExpr>>> {
        // The default adapter resolves the field of a column in the file, also an absent one.
        // DataFusion can only use this form as a row filter, not a field of a cast.
        if is_field_of_column(&expr) {
            return Ok(Transformed::new(expr, false, TreeNodeRecursion::Jump));
        }
        let requested = expr
            .downcast_ref::<Column>()
            .and_then(|column| self.logical.fields().find(column.name()));
        match requested {
            Some((index, field)) if field != &self.extended.fields()[index] => {
                let cast = CastExpr::new_with_target_field(expr, Arc::clone(field), None);
                Ok(Transformed::new(
                    Arc::new(cast),
                    true,
                    TreeNodeRecursion::Jump,
                ))
            }
            Some(_) | None => Ok(Transformed::no(expr)),
        }
    }
}

impl PhysicalExprAdapter for AbsentFieldsAdapter {
    fn rewrite(&self, expr: Arc<dyn PhysicalExpr>) -> Result<Arc<dyn PhysicalExpr>> {
        let expr = expr.transform_down(|expr| self.cast_to_requested(expr));
        self.inner.rewrite(expr.data()?)
    }
}

fn is_field_of_column(expr: &Arc<dyn PhysicalExpr>) -> bool {
    ScalarFunctionExpr::try_downcast_func::<GetFieldFunc>(expr.as_ref())
        .and_then(|get_field| get_field.args().first())
        .is_some_and(|source| source.downcast_ref::<Column>().is_some())
}

/// `requested` with the structs in it extended, or `None` if there is nothing to extend.
fn extend_fields(requested: &Fields, in_file: &Fields) -> Option<Fields> {
    let mut any_extended = false;
    let fields = requested
        .iter()
        .map(|field| {
            let extended = in_file
                .find(field.name())
                .and_then(|(_, in_file)| extend_struct(field, in_file));
            any_extended |= extended.is_some();
            extended.map_or_else(|| Arc::clone(field), Arc::new)
        })
        .collect();
    any_extended.then_some(fields)
}

fn extend_struct(requested: &Field, in_file: &Field) -> Option<Field> {
    let (DataType::Struct(fields), DataType::Struct(in_file)) =
        (requested.data_type(), in_file.data_type())
    else {
        return None;
    };
    let extended = if fields
        .iter()
        .any(|field| in_file.find(field.name()).is_some())
    {
        extend_fields(fields, in_file)?
    } else {
        fields.iter().chain(in_file.first()).cloned().collect()
    };
    Some(requested.clone().with_data_type(DataType::Struct(extended)))
}

#[cfg(test)]
mod tests;
