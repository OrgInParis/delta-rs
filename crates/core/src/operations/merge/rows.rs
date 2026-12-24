//! Passes on the rows that a merge writes, the rows of each operation in batches of their own.
//!
//! The new values of a row follow from its operation, so a projection above this operator picks
//! them with a `CASE` over the operation. For a batch with several operations, `CASE` copies the
//! rows apart and together again. For a batch with one operation it returns the columns as they
//! are. A merge often changes a few rows of a file and copies all others, and the join returns the
//! copied ones in long runs. This operator passes such a run on as a slice, so the copied rows
//! reach the writer without a copy of their values.
//!
//! The change data feed needs an updated row twice, before and after the update. This operator adds
//! the second one, and leaves out the rows that a merge does not write.

use std::fmt;
use std::sync::Arc;

use arrow::array::{Array, AsArray, BooleanArray, RecordBatch, UInt64Array};
use arrow::compute::take_record_batch;
use arrow::datatypes::{Int32Type, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DFSchemaRef, DataFusionError, Result, internal_err};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, LogicalPlan, UserDefinedLogicalNodeCore};
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    ReplaceChildrenOptions, SendableRecordBatchStream,
};
use futures::{StreamExt as _, stream};

use super::{OPERATION_COLUMN, PREIMAGE_COLUMN};

/// A run of rows with one operation passes on as a slice from this length. Shorter runs are
/// copied together, so that the writer does not get a batch for each of a few rows.
const LONG_RUN: usize = 1024;

/// What becomes of the rows of an operation.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, serde::Serialize, serde::Deserialize,
)]
pub(crate) enum Rows {
    /// The merge does not write them.
    Dropped,
    Written,
    /// They pass twice, the first time with [`PREIMAGE_COLUMN`] set.
    WithPreimage,
}

/// The logical node of [`MergeRowsExec`]. Its input has the columns [`OPERATION_COLUMN`] and
/// [`PREIMAGE_COLUMN`], and the latter is not set in any row.
#[derive(Debug, Hash, Eq, PartialEq, PartialOrd)]
pub(crate) struct MergeRows {
    pub(super) input: LogicalPlan,
    /// By operation
    pub(super) rows: Vec<Rows>,
}

impl UserDefinedLogicalNodeCore for MergeRows {
    fn name(&self) -> &str {
        "MergeRows"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.input]
    }

    fn schema(&self) -> &DFSchemaRef {
        self.input.schema()
    }

    fn expressions(&self) -> Vec<Expr> {
        vec![]
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "MergeRows")
    }

    fn with_exprs_and_inputs(&self, _: Vec<Expr>, inputs: Vec<LogicalPlan>) -> Result<Self> {
        let [input] = <[_; 1]>::try_from(inputs)
            .map_err(|_| DataFusionError::Internal("MergeRows has one input".to_string()))?;
        Ok(Self {
            input,
            rows: self.rows.clone(),
        })
    }
}

#[derive(Debug)]
pub(crate) struct MergeRowsExec {
    input: Arc<dyn ExecutionPlan>,
    rows: Vec<Rows>,
    properties: Arc<PlanProperties>,
}

impl MergeRowsExec {
    pub(crate) fn new(input: Arc<dyn ExecutionPlan>, rows: Vec<Rows>) -> Self {
        // The rows change their order, and a value that the input has in all rows can be another
        // one in the rows that pass twice.
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(input.schema()),
            input.properties().partitioning.clone(),
            input.properties().emission_type,
            input.properties().boundedness,
        ));
        Self {
            input,
            rows,
            properties,
        }
    }

    pub(crate) fn rows(&self) -> &[Rows] {
        &self.rows
    }
}

impl DisplayAs for MergeRowsExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "MergeRows")
    }
}

impl ExecutionPlan for MergeRowsExec {
    fn name(&self) -> &str {
        Self::static_name()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    /// The rows only pass, which more partitions do not make faster.
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let Ok([input]) = <[_; 1]>::try_from(children) else {
            return internal_err!("MergeRowsExec has one input");
        };
        Ok(Arc::new(Self::new(input, self.rows.clone())))
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let split = Split::try_new(&input.schema(), self.rows.clone())?;
        let batches =
            input.flat_map(
                move |batch| match batch.and_then(|batch| split.batches(&batch)) {
                    Ok(batches) => stream::iter(batches.into_iter().map(Ok).collect::<Vec<_>>()),
                    Err(error) => stream::iter(vec![Err(error)]),
                },
            );
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            batches,
        )))
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
}

struct Split {
    rows: Vec<Rows>,
    operation: usize,
    preimage: usize,
}

impl Split {
    fn try_new(schema: &SchemaRef, rows: Vec<Rows>) -> Result<Self> {
        Ok(Self {
            rows,
            operation: schema.index_of(OPERATION_COLUMN)?,
            preimage: schema.index_of(PREIMAGE_COLUMN)?,
        })
    }

    /// The rows that `batch` contributes, each batch with the rows of one operation.
    fn batches(&self, batch: &RecordBatch) -> Result<Vec<RecordBatch>> {
        let Some(operations) = batch.column(self.operation).as_primitive_opt::<Int32Type>() else {
            return internal_err!("the operation of a merge is not an Int32");
        };
        if operations.null_count() > 0 {
            return internal_err!("a row of a merge has no operation");
        }
        let mut batches = Vec::new();
        let mut short = vec![Vec::new(); self.rows.len()];
        let mut start = 0;
        for run in operations.values().chunk_by(|one, next| one == next) {
            let end = start + run.len();
            let Some(operation) = usize::try_from(run[0])
                .ok()
                .filter(|operation| *operation < self.rows.len())
            else {
                return internal_err!("a merge has no operation {}", run[0]);
            };
            if run.len() >= LONG_RUN || run.len() == batch.num_rows() {
                self.pass(operation, batch.slice(start, run.len()), &mut batches)?;
            } else {
                short[operation].extend(start as u64..end as u64);
            }
            start = end;
        }
        for (operation, rows) in short.into_iter().enumerate() {
            if !rows.is_empty() && self.rows[operation] != Rows::Dropped {
                let rows = take_record_batch(batch, &UInt64Array::from(rows))?;
                self.pass(operation, rows, &mut batches)?;
            }
        }
        Ok(batches)
    }

    fn pass(
        &self,
        operation: usize,
        batch: RecordBatch,
        batches: &mut Vec<RecordBatch>,
    ) -> Result<()> {
        match self.rows[operation] {
            Rows::Dropped => return Ok(()),
            Rows::Written => {}
            Rows::WithPreimage => {
                let mut columns = batch.columns().to_vec();
                columns[self.preimage] = Arc::new(BooleanArray::from(vec![true; batch.num_rows()]));
                batches.push(RecordBatch::try_new(batch.schema(), columns)?);
            }
        }
        batches.push(batch);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, Int32Array, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::physical_plan::{collect, displayable};

    const ALL: [Rows; 3] = [Rows::WithPreimage, Rows::Written, Rows::Dropped];

    /// One row for each operation, numbered from 0.
    fn numbered(operations: impl IntoIterator<Item = i32>) -> RecordBatch {
        let operations = Int32Array::from_iter_values(operations);
        let count = operations.len();
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new(OPERATION_COLUMN, DataType::Int32, true),
            Field::new(PREIMAGE_COLUMN, DataType::Boolean, false),
        ]);
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from_iter_values(0..count as i64)),
            Arc::new(operations),
            Arc::new(BooleanArray::from(vec![false; count])),
        ];
        RecordBatch::try_new(Arc::new(schema), columns).unwrap()
    }

    fn operator(batches: Vec<RecordBatch>, rows: &[Rows]) -> Arc<dyn ExecutionPlan> {
        let schema = batches[0].schema();
        let input = MemorySourceConfig::try_new_exec(&[batches], schema, None).unwrap();
        Arc::new(MergeRowsExec::new(input, rows.to_vec()))
    }

    async fn pass(batch: &RecordBatch, rows: &[Rows]) -> Vec<RecordBatch> {
        let plan = operator(vec![batch.clone()], rows);
        collect(plan, Arc::default()).await.unwrap()
    }

    /// The first and the last id, the number of rows, and the marker of the preimage.
    fn summary(batch: &RecordBatch) -> (i64, i64, usize, bool) {
        let ids = ids(batch);
        let preimage = batch.column(2).as_boolean();
        assert!(
            preimage
                .iter()
                .all(|value| value == preimage.iter().next().unwrap())
        );
        (ids[0], ids[ids.len() - 1], ids.len(), preimage.value(0))
    }

    fn ids(batch: &RecordBatch) -> &[i64] {
        batch
            .column(0)
            .as_primitive::<arrow::datatypes::Int64Type>()
            .values()
    }

    #[tokio::test]
    async fn an_updated_row_passes_twice_and_a_dropped_one_never() {
        let batch = numbered([0, 1, 2, 1, 0]);
        let passed = pass(&batch, &ALL).await;
        assert_eq!(
            passed.iter().map(summary).collect::<Vec<_>>(),
            [(0, 4, 2, true), (0, 4, 2, false), (1, 3, 2, false)]
        );
    }

    #[tokio::test]
    async fn long_runs_and_batches_of_one_operation_are_not_copied() {
        let long = LONG_RUN as i64;
        let operations =
            |copied: usize| [vec![0; 2], vec![1; copied], vec![2; 1], vec![1; 3]].concat();
        let batch = numbered(operations(LONG_RUN));
        let passed = pass(&batch, &ALL).await;
        assert_eq!(
            passed.iter().map(summary).collect::<Vec<_>>(),
            [
                (2, long + 1, LONG_RUN, false),
                (0, 1, 2, true),
                (0, 1, 2, false),
                (long + 3, long + 5, 3, false),
            ]
        );
        assert_eq!(ids(&passed[0]).as_ptr(), ids(&batch)[2..].as_ptr());

        // One row less, and all copied rows of the batch are taken together.
        let passed = pass(&numbered(operations(LONG_RUN - 1)), &ALL).await;
        assert_eq!(
            passed.iter().map(summary).collect::<Vec<_>>(),
            [
                (0, 1, 2, true),
                (0, 1, 2, false),
                (2, long + 4, LONG_RUN + 2, false),
            ]
        );

        let batch = numbered([0; 3]);
        let passed = pass(&batch, &ALL).await;
        assert_eq!(passed.len(), 2);
        for passed in &passed {
            assert_eq!(ids(passed).as_ptr(), ids(&batch).as_ptr());
        }
    }

    #[tokio::test]
    async fn a_row_without_a_known_operation_is_an_error() {
        let known = numbered([0]);
        let with = |operations: ArrayRef| {
            let mut fields = known.schema().fields().to_vec();
            fields[1] = Arc::new(Field::new(
                OPERATION_COLUMN,
                operations.data_type().clone(),
                true,
            ));
            let mut columns = known.columns().to_vec();
            columns[1] = operations;
            RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
        };
        for (batch, reason) in [
            (numbered([3]), "a merge has no operation 3"),
            (numbered([-1]), "a merge has no operation -1"),
            (
                with(Arc::new(Int32Array::from(vec![None]))),
                "a row of a merge has no operation",
            ),
            (
                with(Arc::new(Int64Array::from(vec![0]))),
                "the operation of a merge is not an Int32",
            ),
        ] {
            let error = collect(operator(vec![batch], &ALL), Arc::default())
                .await
                .unwrap_err()
                .to_string();
            assert!(error.contains(reason), "{error}");
        }
    }

    #[test]
    fn the_operator_keeps_its_rows_when_the_plan_around_it_changes() {
        let plan = operator(vec![numbered([0])], &ALL);
        assert_eq!(
            displayable(plan.as_ref()).one_line().to_string().trim(),
            "MergeRows"
        );
        let input = Arc::clone(plan.children()[0]);
        let again = Arc::clone(&plan)
            .with_new_children(vec![Arc::clone(&input)])
            .unwrap();
        assert_eq!(again.downcast_ref::<MergeRowsExec>().unwrap().rows(), ALL);
        assert_eq!(again.benefits_from_input_partitioning(), [false]);
        assert!(
            plan.with_new_children(vec![Arc::clone(&input), input])
                .is_err()
        );
    }
}
