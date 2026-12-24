use std::collections::{HashMap, VecDeque};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};

use arrow::array::{Array, BooleanArray, Int32Array, RecordBatch, UInt64Array};
use arrow::compute::{filter_record_batch, take_record_batch};
use arrow::datatypes::SchemaRef;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::context::SessionState;
use datafusion::logical_expr::{
    Expr, ExprSchemable, Extension, LogicalPlan, UserDefinedLogicalNodeCore, cast, col,
    conditional_expressions::CaseBuilder, lit, when,
};
use datafusion::physical_expr::Distribution;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan,
    InputDistributionRequirements, PhysicalExpr, RecordBatchStream, ReplaceChildrenOptions,
    SendableRecordBatchStream, apply_expression_roots,
};
use datafusion::prelude::DataFrame;
use futures::{Stream, StreamExt};
use roaring::RoaringTreemap;

use crate::DeltaTableError;
use crate::delta_datafusion::get_path_column;
use crate::operations::common::assignment::Assignments;
use crate::operations::merge::{
    DUPLICATE_MATCH_MARKER_COLUMNS, MatchParticipationClass, OPERATION_COLUMN, OperationType,
    TARGET_MATCH_CARDINALITY_CLASS_COLUMN, TARGET_ROW_ORDINAL_IN_FILE_COLUMN,
};

#[derive(Debug)]
pub(crate) struct MergeValidationExec {
    input: Arc<dyn ExecutionPlan>,
    file_expr: Arc<dyn PhysicalExpr>,
    file_column: Arc<String>,
    row_ordinal_column: Arc<String>,
}

impl MergeValidationExec {
    pub(crate) fn transport_fields(&self) -> (String, String, Arc<dyn PhysicalExpr>) {
        (
            self.file_column.as_ref().clone(),
            self.row_ordinal_column.as_ref().clone(),
            self.file_expr.clone(),
        )
    }

    pub(crate) fn new(
        input: Arc<dyn ExecutionPlan>,
        file_expr: Arc<dyn PhysicalExpr>,
        file_column: Arc<String>,
        row_ordinal_column: Arc<String>,
    ) -> Self {
        Self {
            input,
            file_expr,
            file_column,
            row_ordinal_column,
        }
    }
}

impl ExecutionPlan for MergeValidationExec {
    fn name(&self) -> &str {
        Self::static_name()
    }

    fn schema(&self) -> SchemaRef {
        self.input.schema()
    }

    fn properties(&self) -> &Arc<datafusion::physical_plan::PlanProperties> {
        self.input.properties()
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        self.input_distribution_requirements().into_per_child()
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        InputDistributionRequirements::new(vec![Distribution::KeyPartitioned(vec![Arc::clone(
            &self.file_expr,
        )])])
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(DataFusionError::Plan(
                "MergeValidationExec wrong number of children".to_string(),
            ));
        }
        Ok(Arc::new(Self::new(
            children[0].clone(),
            self.file_expr.clone(),
            Arc::clone(&self.file_column),
            Arc::clone(&self.row_ordinal_column),
        )))
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        Ok(Box::pin(MergeValidationStream::new(
            input,
            self.schema(),
            Arc::clone(&self.file_column),
            Arc::clone(&self.row_ordinal_column),
        )))
    }

    fn apply_expressions(
        &self,
        expr_rewriter: &mut dyn FnMut(
            &Arc<dyn PhysicalExpr>,
        ) -> Result<TreeNodeRecursion, DataFusionError>,
    ) -> Result<TreeNodeRecursion, DataFusionError> {
        apply_expression_roots([&self.file_expr], expr_rewriter)
    }
}

impl DisplayAs for MergeValidationExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(f, "MergeValidation")?;
                Ok(())
            }
        }
    }
}

/// Match state of the target rows of one file, as sets of row ordinals.
#[derive(Default)]
struct FileMatches {
    /// Rows that a source row matched with a clause that changes the target row
    action: RoaringTreemap,
    /// Rows that a source row matched with an unconditional delete clause
    unconditional_delete: RoaringTreemap,
    /// Rows with a buffered match without an action, in case no other match is passed on
    buffered_noop: RoaringTreemap,
}

struct MergeValidationStream {
    schema: SchemaRef,
    input: SendableRecordBatchStream,
    file_column: Arc<String>,
    row_ordinal_column: Arc<String>,
    file_id_by_path: HashMap<String, usize>,
    file_paths: Vec<String>,
    /// Match state of the target rows, by file id
    target_row_state: Vec<FileMatches>,
    buffered_noops: VecDeque<BufferedNoops>,
    input_ended: bool,
}

/// The matches without an action of one input batch. They wait for the end of the input,
/// because a later match of the same target row can replace them.
///
/// The rows stay together in one batch. In a batch of its own, each row needs one array with
/// its own buffers for each column, also for each nested one, which can take many times the
/// memory of the values.
struct BufferedNoops {
    rows: RecordBatch,
    /// File id and row ordinal of the target row of each row
    targets: Vec<(usize, u64)>,
}

impl MergeValidationStream {
    fn new(
        input: SendableRecordBatchStream,
        schema: SchemaRef,
        file_column: Arc<String>,
        row_ordinal_column: Arc<String>,
    ) -> Self {
        Self {
            schema,
            input,
            file_column,
            row_ordinal_column,
            file_id_by_path: HashMap::new(),
            file_paths: Vec::new(),
            target_row_state: Vec::new(),
            buffered_noops: VecDeque::new(),
            input_ended: false,
        }
    }

    fn intern_file_id(&mut self, file_path: &str) -> usize {
        if let Some(file_id) = self.file_id_by_path.get(file_path) {
            *file_id
        } else {
            let file_id = self.file_paths.len();
            let file_path = file_path.to_string();
            self.file_id_by_path.insert(file_path.clone(), file_id);
            self.file_paths.push(file_path);
            self.target_row_state.push(FileMatches::default());
            file_id
        }
    }

    fn validate_batch(&mut self, batch: &RecordBatch) -> DataFusionResult<Option<RecordBatch>> {
        let file_dictionary =
            get_path_column(batch, self.file_column.as_str()).map_err(DataFusionError::from)?;
        let file_keys = file_dictionary.keys();
        let mut key_map = Vec::with_capacity(file_dictionary.values().len());
        for file_name in file_dictionary.values().into_iter() {
            key_map.push(file_name.map(|path| self.intern_file_id(path)));
        }

        let row_ordinal_col = batch
            .column_by_name(self.row_ordinal_column.as_str())
            .ok_or_else(|| {
                DataFusionError::External(Box::new(DeltaTableError::Generic(format!(
                    "Required column {} is missing",
                    self.row_ordinal_column
                ))))
            })?;

        let row_ordinal_array = row_ordinal_col
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                DataFusionError::External(Box::new(DeltaTableError::Generic(format!(
                    "Column {} is not UInt64",
                    self.row_ordinal_column
                ))))
            })?;

        let cardinality_class_col = batch
            .column_by_name(TARGET_MATCH_CARDINALITY_CLASS_COLUMN)
            .ok_or_else(|| {
                DataFusionError::External(Box::new(DeltaTableError::Generic(
                    "Required column __delta_rs_match_cardinality_class is missing".to_string(),
                )))
            })?;

        let cardinality_class_array = cardinality_class_col
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| {
                DataFusionError::External(Box::new(DeltaTableError::Generic(
                    "Column __delta_rs_match_cardinality_class is not Int32".to_string(),
                )))
            })?;

        let mut keep_mask = vec![true; batch.num_rows()];
        let mut noop_rows = Vec::new();
        let mut noop_targets = Vec::new();

        #[allow(clippy::needless_range_loop)]
        for row in 0..batch.num_rows() {
            if cardinality_class_array.is_null(row) {
                continue;
            }

            let cardinality_class = cardinality_class_array.value(row);

            if !is_candidate_match(cardinality_class) {
                continue;
            }

            if file_keys.is_null(row) || row_ordinal_array.is_null(row) {
                continue;
            }

            let file_key = file_keys.value(row) as usize;
            let Some(file_id) = key_map[file_key] else {
                continue;
            };

            keep_mask[row] = false;
            let ordinal = row_ordinal_array.value(row);

            let matches = &mut self.target_row_state[file_id];

            // A match without a duplicate error is the first match with a clause that
            // changes the target row, when its ordinal is new in its set.
            let (is_duplicate, is_first_winner) = match cardinality_class {
                c if c == MatchParticipationClass::MatchedAction as i32 => {
                    let is_new = matches.action.insert(ordinal);
                    (
                        !is_new || matches.unconditional_delete.contains(ordinal),
                        true,
                    )
                }
                c if c == MatchParticipationClass::MatchedUnconditionalDelete as i32 => (
                    matches.action.contains(ordinal),
                    matches.unconditional_delete.insert(ordinal),
                ),
                _ => (false, false),
            };

            if is_duplicate {
                let file_path = self.file_paths[file_id].as_str();
                return Err(DataFusionError::External(Box::new(
                    DeltaTableError::Generic(format!(
                        "MERGE matched a target row with multiple source rows that satisfy duplicate relevant WHEN MATCHED clauses (file: {}, row ordinal in file: {})",
                        file_path, ordinal
                    )),
                )));
            }

            if cardinality_class == MatchParticipationClass::MatchedNoop as i32 {
                if !matches.action.contains(ordinal)
                    && !matches.unconditional_delete.contains(ordinal)
                    && matches.buffered_noop.insert(ordinal)
                {
                    noop_rows.push(row as u64);
                    noop_targets.push((file_id, ordinal));
                }
            } else if is_first_winner {
                matches.buffered_noop.remove(ordinal);
                keep_mask[row] = true;
            }
        }

        if !noop_rows.is_empty() {
            self.buffered_noops.push_back(BufferedNoops {
                rows: take_record_batch(batch, &UInt64Array::from(noop_rows))?,
                targets: noop_targets,
            });
        }

        if keep_mask.iter().all(|keep| *keep) {
            Ok(Some(batch.clone()))
        } else if keep_mask.iter().any(|keep| *keep) {
            Ok(Some(filter_record_batch(
                batch,
                &BooleanArray::from(keep_mask),
            )?))
        } else {
            Ok(None)
        }
    }

    /// The next buffered matches whose target rows no other match has replaced.
    fn next_buffered_noops(&mut self) -> DataFusionResult<Option<RecordBatch>> {
        while let Some(BufferedNoops { rows, targets }) = self.buffered_noops.pop_front() {
            let remaining: BooleanArray = targets
                .iter()
                .map(|&(file_id, ordinal)| {
                    Some(
                        self.target_row_state[file_id]
                            .buffered_noop
                            .contains(ordinal),
                    )
                })
                .collect();
            match remaining.true_count() {
                0 => continue,
                count if count == rows.num_rows() => return Ok(Some(rows)),
                _ => return Ok(Some(filter_record_batch(&rows, &remaining)?)),
            }
        }
        Ok(None)
    }
}

fn is_candidate_match(cardinality_class: i32) -> bool {
    cardinality_class == MatchParticipationClass::MatchedNoop as i32
        || cardinality_class == MatchParticipationClass::MatchedUnconditionalDelete as i32
        || cardinality_class == MatchParticipationClass::MatchedAction as i32
}

impl Stream for MergeValidationStream {
    type Item = DataFusionResult<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        while !self.input_ended {
            match ready!(self.input.poll_next_unpin(cx)) {
                Some(Ok(batch)) => {
                    if let Some(batch) = self.validate_batch(&batch).transpose() {
                        return Poll::Ready(Some(batch));
                    }
                }
                Some(Err(err)) => return Poll::Ready(Some(Err(err))),
                None => self.input_ended = true,
            }
        }
        Poll::Ready(self.next_buffered_noops().transpose())
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.input.size_hint()
    }
}

impl RecordBatchStream for MergeValidationStream {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

/// `new_rows_file` is a file that the rows without a target row go with. Else they are distributed
/// like the rows of one more file.
pub(super) fn build_duplicate_match_validation_plan(
    input: LogicalPlan,
    state: &SessionState,
    ops: &[(Assignments, OperationType, MatchParticipationClass)],
    file_column: Arc<String>,
    new_rows_file: Option<&str>,
) -> DataFusionResult<LogicalPlan> {
    let mut cardinality_when = Vec::with_capacity(ops.len());
    let mut cardinality_then = Vec::with_capacity(ops.len());

    for (idx, (_, _, cardinality_class)) in ops.iter().enumerate() {
        cardinality_when.push(lit(idx as i32));
        cardinality_then.push(lit(*cardinality_class as i32));
    }

    let cardinality_class = CaseBuilder::new(
        Some(Box::new(col(OPERATION_COLUMN))),
        cardinality_when,
        cardinality_then,
        Some(Box::new(lit(0))),
    )
    .end()?;

    let input = DataFrame::new(state.clone(), input)
        .with_column(TARGET_MATCH_CARDINALITY_CLASS_COLUMN, cardinality_class)?
        .into_unoptimized_plan();

    let file = col(file_column.as_str());
    let file_expr = match new_rows_file {
        Some(new_rows_file) => {
            let data_type = file.get_type(input.schema())?;
            let new_rows_file = cast(lit(new_rows_file), data_type);
            when(file.clone().is_null(), new_rows_file).otherwise(file)?
        }
        None => file,
    };
    let validated = LogicalPlan::Extension(Extension {
        node: Arc::new(MergeValidation {
            input,
            file_expr,
            file_column: Arc::clone(&file_column),
            row_ordinal_column: Arc::new(TARGET_ROW_ORDINAL_IN_FILE_COLUMN.to_string()),
        }),
    });

    Ok(DataFrame::new(state.clone(), validated)
        .drop_columns(DUPLICATE_MATCH_MARKER_COLUMNS)?
        .into_unoptimized_plan())
}

#[derive(Debug, Hash, Eq, PartialEq, PartialOrd)]
pub(crate) struct MergeValidation {
    pub(super) input: LogicalPlan,
    pub(super) file_expr: Expr,
    pub(super) file_column: Arc<String>,
    pub(super) row_ordinal_column: Arc<String>,
}

impl UserDefinedLogicalNodeCore for MergeValidation {
    fn name(&self) -> &str {
        "MergeValidation"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.input]
    }

    fn schema(&self) -> &datafusion::common::DFSchemaRef {
        self.input.schema()
    }

    fn expressions(&self) -> Vec<Expr> {
        vec![self.file_expr.clone()]
    }

    fn fmt_for_explain(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "MergeValidation")
    }

    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<datafusion::logical_expr::Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> DataFusionResult<Self> {
        Ok(Self {
            input: inputs[0].clone(),
            file_expr: exprs[0].clone(),
            file_column: Arc::clone(&self.file_column),
            row_ordinal_column: Arc::clone(&self.row_ordinal_column),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{DictionaryArray, Int32Array, RecordBatch, UInt64Array};
    use arrow::datatypes::{DataType, Field, Schema, UInt16Type};
    use arrow_array::builder::StringDictionaryBuilder;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use futures::TryStreamExt;

    use crate::delta_datafusion::PATH_COLUMN;
    use crate::operations::merge::TARGET_ROW_ORDINAL_IN_FILE_COLUMN;

    fn batch(target_indices: Vec<u64>, classes: Vec<i32>) -> RecordBatch {
        batch_with_files(
            vec!["a.parquet"; target_indices.len()],
            target_indices,
            classes,
        )
    }

    fn batch_with_files(
        file_paths: Vec<&str>,
        target_ordinals: Vec<u64>,
        classes: Vec<i32>,
    ) -> RecordBatch {
        let mut file_paths_builder = StringDictionaryBuilder::<UInt16Type>::new();
        for file_path in file_paths {
            file_paths_builder.append_value(file_path);
        }
        let file_paths: DictionaryArray<UInt16Type> = file_paths_builder.finish();

        let schema = Arc::new(Schema::new(vec![
            Field::new(
                PATH_COLUMN,
                DataType::Dictionary(DataType::UInt16.into(), DataType::Utf8.into()),
                false,
            ),
            Field::new(TARGET_ROW_ORDINAL_IN_FILE_COLUMN, DataType::UInt64, false),
            Field::new(
                TARGET_MATCH_CARDINALITY_CLASS_COLUMN,
                DataType::Int32,
                false,
            ),
        ]));

        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(file_paths),
                Arc::new(UInt64Array::from(target_ordinals)),
                Arc::new(Int32Array::from(classes)),
            ],
        )
        .expect("failed to build test batch")
    }

    fn empty_stream(schema: SchemaRef) -> SendableRecordBatchStream {
        let stream = futures::stream::iter(Vec::<DataFusionResult<RecordBatch>>::new());
        Box::pin(RecordBatchStreamAdapter::new(schema, Box::pin(stream)))
    }

    fn stream_from_batches(batches: Vec<RecordBatch>) -> SendableRecordBatchStream {
        let schema = batches
            .first()
            .expect("expected at least one batch")
            .schema();
        let stream = futures::stream::iter(batches.into_iter().map(Ok));
        Box::pin(RecordBatchStreamAdapter::new(schema, Box::pin(stream)))
    }

    async fn collect_validated(batches: Vec<RecordBatch>) -> DataFusionResult<Vec<RecordBatch>> {
        let schema = batches
            .first()
            .expect("expected at least one batch")
            .schema();
        let stream = MergeValidationStream::new(
            stream_from_batches(batches),
            schema,
            Arc::new(PATH_COLUMN.to_string()),
            Arc::new(TARGET_ROW_ORDINAL_IN_FILE_COLUMN.to_string()),
        );

        stream.try_collect::<Vec<_>>().await
    }

    fn output_rows(batches: &[RecordBatch]) -> Vec<(u64, i32)> {
        batches
            .iter()
            .flat_map(|batch| {
                let ordinals = batch
                    .column_by_name(TARGET_ROW_ORDINAL_IN_FILE_COLUMN)
                    .expect("ordinal column exists")
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .expect("ordinal column is UInt64");
                let classes = batch
                    .column_by_name(TARGET_MATCH_CARDINALITY_CLASS_COLUMN)
                    .expect("class column exists")
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .expect("class column is Int32");

                (0..batch.num_rows())
                    .map(|row| (ordinals.value(row), classes.value(row)))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn validate(b: &RecordBatch) -> DataFusionResult<()> {
        validate_batches(std::slice::from_ref(b))
    }

    fn validate_batches(batches: &[RecordBatch]) -> DataFusionResult<()> {
        let schema = batches
            .first()
            .expect("expected at least one batch")
            .schema();
        let mut s = MergeValidationStream::new(
            empty_stream(schema.clone()),
            schema,
            Arc::new(PATH_COLUMN.to_string()),
            Arc::new(TARGET_ROW_ORDINAL_IN_FILE_COLUMN.to_string()),
        );
        for batch in batches {
            s.validate_batch(batch)?;
        }
        Ok(())
    }

    #[test]
    fn test_duplicate_fails() {
        let b = batch(
            vec![10, 10],
            vec![
                MatchParticipationClass::MatchedAction as i32,
                MatchParticipationClass::MatchedAction as i32,
            ],
        );

        let err = validate(&b).expect_err("expected duplicate violation");
        assert!(err.to_string().contains(
            "duplicate relevant WHEN MATCHED clauses (file: a.parquet, row ordinal in file: 10)"
        ));
    }

    #[test]
    fn test_no_duplicate_passes() {
        let b = batch(
            vec![10, 11],
            vec![
                MatchParticipationClass::MatchedAction as i32,
                MatchParticipationClass::MatchedAction as i32,
            ],
        );

        validate(&b).expect("should not fail for non-duplicate matches");
    }

    #[test]
    fn test_unconditional_duplicate_deletes_passes() {
        let b = batch(
            vec![30, 30],
            vec![
                MatchParticipationClass::MatchedUnconditionalDelete as i32,
                MatchParticipationClass::MatchedUnconditionalDelete as i32,
            ],
        );

        validate(&b).expect("unconditional duplicate deletes should be allowed");
    }

    #[test]
    fn test_unconditional_and_conditional_duplicate_deletes_fails() {
        let b = batch(
            vec![40, 40],
            vec![
                MatchParticipationClass::MatchedUnconditionalDelete as i32,
                MatchParticipationClass::MatchedAction as i32,
            ],
        );

        let err = validate(&b).expect_err("expected duplicate violation");
        assert!(err.to_string().contains(
            "duplicate relevant WHEN MATCHED clauses (file: a.parquet, row ordinal in file: 40)"
        ));
    }

    #[test]
    fn test_matched_noop_rows_do_not_count_as_duplicates() {
        let b = batch(
            vec![10, 10],
            vec![
                MatchParticipationClass::MatchedNoop as i32,
                MatchParticipationClass::MatchedNoop as i32,
            ],
        );

        validate(&b).expect("matched no op rows should not be treated as duplicates");
    }

    #[test]
    fn test_ignore_rows_do_not_allocate_validation_state() {
        let b = batch(
            vec![10, 11],
            vec![
                MatchParticipationClass::Ignore as i32,
                MatchParticipationClass::Ignore as i32,
            ],
        );
        let schema = b.schema();
        let mut s = MergeValidationStream::new(
            empty_stream(schema.clone()),
            schema,
            Arc::new(PATH_COLUMN.to_string()),
            Arc::new(TARGET_ROW_ORDINAL_IN_FILE_COLUMN.to_string()),
        );

        s.validate_batch(&b).expect("ignore rows pass validation");

        assert!(
            s.target_row_state.iter().all(|m| m.action.is_empty()
                && m.unconditional_delete.is_empty()
                && m.buffered_noop.is_empty()),
            "ignore rows are irrelevant to duplicate validation state"
        );
    }

    #[test]
    fn test_one_matched_action_and_one_matched_noop_passes() {
        let b = batch(
            vec![10, 10],
            vec![
                MatchParticipationClass::MatchedNoop as i32,
                MatchParticipationClass::MatchedAction as i32,
            ],
        );

        validate(&b).expect("matched noop + one matched action should pass");
    }

    #[test]
    fn test_same_row_ordinal_in_different_files_does_not_collide() {
        let b = batch_with_files(
            vec!["a.parquet", "b.parquet"],
            vec![1, 1],
            vec![
                MatchParticipationClass::MatchedAction as i32,
                MatchParticipationClass::MatchedAction as i32,
            ],
        );

        validate(&b).expect("row ordinals must be scoped by file");
    }

    #[test]
    fn test_duplicate_across_batches_with_changed_dictionary_indices_fails() {
        let first = batch_with_files(
            vec!["a.parquet"],
            vec![7],
            vec![MatchParticipationClass::MatchedAction as i32],
        );
        let second = batch_with_files(
            vec!["b.parquet", "a.parquet"],
            vec![99, 7],
            vec![
                MatchParticipationClass::MatchedNoop as i32,
                MatchParticipationClass::MatchedAction as i32,
            ],
        );

        let err = validate_batches(&[first, second]).expect_err("expected duplicate violation");
        assert!(err.to_string().contains(
            "duplicate relevant WHEN MATCHED clauses (file: a.parquet, row ordinal in file: 7)"
        ));
    }

    #[test]
    fn test_different_files_across_batches_with_same_dictionary_index_do_not_collide() {
        let first = batch_with_files(
            vec!["a.parquet"],
            vec![7],
            vec![MatchParticipationClass::MatchedAction as i32],
        );
        let second = batch_with_files(
            vec!["b.parquet"],
            vec![7],
            vec![MatchParticipationClass::MatchedAction as i32],
        );

        validate_batches(&[first, second])
            .expect("dictionary keys must be remapped per batch before cross batch validation");
    }

    #[tokio::test]
    async fn test_cross_batch_dedup_outputs_highest_priority_match() {
        let first = batch(
            vec![7, 8, 9],
            vec![
                MatchParticipationClass::MatchedNoop as i32,
                MatchParticipationClass::Ignore as i32,
                MatchParticipationClass::MatchedNoop as i32,
            ],
        );
        let second = batch(vec![7], vec![MatchParticipationClass::MatchedAction as i32]);

        let output = collect_validated(vec![first, second])
            .await
            .expect("validation passes");
        let rows = output_rows(&output);

        assert_eq!(rows.iter().filter(|(ordinal, _)| *ordinal == 7).count(), 1);
        assert!(rows.contains(&(7, MatchParticipationClass::MatchedAction as i32)));
        assert!(rows.contains(&(8, MatchParticipationClass::Ignore as i32)));
        assert!(rows.contains(&(9, MatchParticipationClass::MatchedNoop as i32)));
    }

    #[tokio::test]
    async fn test_matched_noop_rows_of_a_batch_stay_in_one_batch() {
        let noop = MatchParticipationClass::MatchedNoop as i32;
        let action = MatchParticipationClass::MatchedAction as i32;
        let delete = MatchParticipationClass::MatchedUnconditionalDelete as i32;

        let output = collect_validated(vec![
            // Row 3 matches twice, row 4 is changed by a later row of the same batch
            batch(
                vec![1, 2, 3, 3, 4, 4],
                vec![noop, noop, noop, noop, noop, action],
            ),
            // No row of this batch remains
            batch(vec![5, 6], vec![noop, noop]),
            // Row 1 was matched by the first batch, row 4 was changed there
            batch(vec![1, 4, 7], vec![noop, noop, noop]),
            batch(vec![2, 5, 6], vec![action, delete, action]),
        ])
        .await
        .expect("validation passes");

        let output: Vec<_> = output
            .iter()
            .map(|batch| output_rows(std::slice::from_ref(batch)))
            .collect();
        assert_eq!(
            output,
            [
                vec![(4, action)],
                vec![(2, action), (5, delete), (6, action)],
                vec![(1, noop), (3, noop)],
                vec![(7, noop)],
            ]
        );
    }

    #[tokio::test]
    async fn test_a_replaced_noop_is_dropped_in_its_own_file_only() {
        let noop = MatchParticipationClass::MatchedNoop as i32;
        let action = MatchParticipationClass::MatchedAction as i32;

        let output = collect_validated(vec![
            batch_with_files(vec!["a.parquet", "b.parquet"], vec![1, 1], vec![noop, noop]),
            batch_with_files(vec!["b.parquet"], vec![1], vec![action]),
        ])
        .await
        .expect("validation passes");

        assert_eq!(output_rows(&output), [(1, action), (1, noop)]);
        let files = get_path_column(&output[1], PATH_COLUMN).expect("file column exists");
        assert_eq!(
            files.into_iter().flatten().collect::<Vec<_>>(),
            ["a.parquet"]
        );
    }
}
