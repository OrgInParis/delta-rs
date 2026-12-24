//! Adds the rows that a merge copies to the rows that it changes.
//!
//! A merge that knows the matched rows copies the other rows of their files without a join, so
//! these rows come from scans of their own. An executor can run each partition of a plan as a task
//! that writes its own files. After a union, the few changed rows would then lie in small files,
//! one more with each merge. [`MergeOutputExec`] keeps the changed and the copied rows of a file in
//! one partition, without another exchange of the copied ones.

use std::fmt;
use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, RecordBatch, StringArray, UInt64Array};
use arrow::compute::cast;
use arrow::datatypes::UInt64Type;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{Result, internal_err};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::metrics::Time;
use datafusion::physical_plan::repartition::BatchPartitioner;
use datafusion::physical_plan::stream::RecordBatchReceiverStreamBuilder;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties,
    Partitioning, PlanProperties, ReplaceChildrenOptions, SendableRecordBatchStream,
};
use futures::StreamExt as _;

use super::barrier::find_node;
use super::validation::MergeValidationExec;
use crate::delta_datafusion::StoredRows;

/// Split `rows` into one part for each partition of `changed`, the rows that a merge changes. A
/// file goes to the partition that has its changed rows.
///
/// The parts decide only which rows get into one file. Without an exchange by file in `changed`,
/// the files are spread evenly.
pub(super) fn rows_by_partition(
    changed: &Arc<dyn ExecutionPlan>,
    rows: &StoredRows,
) -> Result<Vec<StoredRows>> {
    let count = changed.output_partitioning().partition_count();
    let mut files: Vec<&str> = rows.files().collect();
    files.sort_unstable();
    let partitions = match find_node::<MergeValidationExec>(changed) {
        Some(validation) => partitions_by_exchange(&validation, &files, count)?,
        None => None,
    };
    let mut parts = vec![StoredRows::default(); count];
    for (index, file) in files.into_iter().enumerate() {
        let partition = match &partitions {
            Some(partitions) => partitions.get(index).copied(),
            None => index.checked_rem(count),
        };
        match partition.and_then(|partition| parts.get_mut(partition)) {
            Some(part) => part.insert(file.to_owned(), rows.of_file(file).to_vec()),
            None => return internal_err!("a file of a merge has no partition"),
        }
    }
    Ok(parts)
}

/// The partition of each of `files` in the input of `validation`. None if that does not have
/// `count` partitions by file.
fn partitions_by_exchange(
    validation: &Arc<dyn ExecutionPlan>,
    files: &[&str],
    count: usize,
) -> Result<Option<Vec<usize>>> {
    let children = validation.children();
    let Some(input) = children.first() else {
        return Ok(None);
    };
    let Partitioning::Hash(keys, partitions) = input.output_partitioning() else {
        return Ok(None);
    };
    let ([key], true) = (keys.as_slice(), *partitions == count) else {
        return Ok(None);
    };
    // The hash of a text depends on its type.
    let names: ArrayRef = Arc::new(StringArray::from_iter_values(files));
    let names = cast(&names, &key.data_type(&input.schema())?)?;
    let indices: ArrayRef = Arc::new(UInt64Array::from_iter_values(0..files.len() as u64));
    let batch = RecordBatch::try_from_iter([("file", names), ("index", indices)])?;
    let by_file = Partitioning::Hash(vec![Arc::new(Column::new("file", 0))], count);
    let mut of_files = vec![0; files.len()];
    BatchPartitioner::try_new(by_file, Time::default(), 0, 1)?.partition(
        batch,
        |partition, batch| {
            for index in batch.column(1).as_primitive::<UInt64Type>().values() {
                if let Some(of_file) = of_files.get_mut(*index as usize) {
                    *of_file = partition;
                }
            }
            Ok(())
        },
    )?;
    Ok(Some(of_files))
}

/// Partition `i` has the rows of partition `i` of both inputs.
#[derive(Debug)]
pub(crate) struct MergeOutputExec {
    changed: Arc<dyn ExecutionPlan>,
    copied: Arc<dyn ExecutionPlan>,
    properties: Arc<PlanProperties>,
}

impl MergeOutputExec {
    pub(crate) fn try_new(
        changed: Arc<dyn ExecutionPlan>,
        copied: Arc<dyn ExecutionPlan>,
    ) -> Result<Self> {
        let count = |plan: &Arc<dyn ExecutionPlan>| plan.output_partitioning().partition_count();
        let partitions = count(&changed);
        if partitions != count(&copied) {
            return internal_err!(
                "a merge has {partitions} partitions with changed rows and {} with copied ones",
                count(&copied)
            );
        }
        // A column can be null in the rows of one input only, which a union takes into account.
        let union = UnionExec::try_new(vec![Arc::clone(&changed), Arc::clone(&copied)])?;
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(union.schema()),
            Partitioning::UnknownPartitioning(partitions),
            union.properties().emission_type,
            union.properties().boundedness,
        ));
        Ok(Self {
            changed,
            copied,
            properties,
        })
    }
}

impl DisplayAs for MergeOutputExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "MergeOutput")
    }
}

impl ExecutionPlan for MergeOutputExec {
    fn name(&self) -> &str {
        Self::static_name()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.changed, &self.copied]
    }

    /// Another partitioning of one input would separate the rows of a file again.
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false, false]
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let Ok([changed, copied]) = <[_; 2]>::try_from(children) else {
            return internal_err!("MergeOutputExec has two inputs");
        };
        Ok(Arc::new(Self::try_new(changed, copied)?))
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
        // Both run at the same time, so the scan of the old files does not wait for the join.
        let mut rows = RecordBatchReceiverStreamBuilder::new(self.schema(), 2);
        for input in self.children() {
            let mut input = input.execute(partition, Arc::clone(&context))?;
            let sender = rows.tx();
            rows.spawn(async move {
                while let Some(batch) = input.next().await {
                    let has_failed = batch.is_err();
                    if sender.send(batch).await.is_err() || has_failed {
                        break;
                    }
                }
                Ok(())
            });
        }
        Ok(rows.build())
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::{Int32Array, StringViewArray};
    use arrow::datatypes::Int32Type;
    use arrow_schema::DataType;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::physical_expr::expressions::col;
    use datafusion::physical_plan::repartition::RepartitionExec;
    use futures::TryStreamExt as _;

    use super::*;

    /// One partition for each of `partitions`, with these numbers.
    fn numbers(partitions: &[Vec<Option<i32>>], nullable: bool) -> Arc<dyn ExecutionPlan> {
        let field = arrow_schema::Field::new("n", DataType::Int32, nullable);
        let schema = Arc::new(arrow_schema::Schema::new(vec![field]));
        let partitions: Vec<_> = partitions
            .iter()
            .map(|numbers| {
                let numbers = Arc::new(Int32Array::from(numbers.clone()));
                vec![RecordBatch::try_new(schema.clone(), vec![numbers]).unwrap()]
            })
            .collect();
        MemorySourceConfig::try_new_exec(&partitions, schema, None).unwrap()
    }

    #[tokio::test]
    async fn a_partition_has_the_rows_of_both_inputs() {
        let changed = numbers(&[vec![Some(1)], vec![Some(2), Some(3)]], false);
        let copied = numbers(&[vec![Some(4), None], vec![]], true);
        let output = Arc::new(MergeOutputExec::try_new(changed.clone(), copied.clone()).unwrap());

        assert_eq!(output.properties().partitioning.partition_count(), 2);
        assert!(output.schema().field(0).is_nullable());
        for (partition, expected) in [
            (0, vec![None, Some(1), Some(4)]),
            (1, vec![Some(2), Some(3)]),
        ] {
            let rows = output.execute(partition, Arc::default()).unwrap();
            let rows: Vec<RecordBatch> = rows.try_collect().await.unwrap();
            let mut actual: Vec<_> = rows
                .iter()
                .flat_map(|batch| batch.column(0).as_primitive::<Int32Type>())
                .collect();
            actual.sort_unstable();
            assert_eq!(actual, expected);
        }

        let recompute = || ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
        let one = numbers(&[vec![Some(1)]], false);
        for (children, expected) in [
            (vec![changed.clone()], "MergeOutputExec has two inputs"),
            (
                vec![changed, one],
                "a merge has 2 partitions with changed rows and 1 with copied ones",
            ),
        ] {
            let error = output.clone().replace_children(children, recompute());
            let error = error.unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
        }
    }

    #[tokio::test]
    async fn an_error_of_an_input_ends_the_rows() {
        let failing = |partitions| {
            let input = numbers(partitions, false);
            let n = col("n", &input.schema()).unwrap();
            let zero = datafusion::physical_expr::expressions::lit(0);
            let divided = datafusion::physical_expr::expressions::binary(
                n,
                datafusion::logical_expr::Operator::Divide,
                zero,
                &input.schema(),
            );
            Arc::new(
                datafusion::physical_plan::projection::ProjectionExec::try_new(
                    [(divided.unwrap(), "n".to_string())],
                    input,
                )
                .unwrap(),
            ) as Arc<dyn ExecutionPlan>
        };
        let (rows, error) = (numbers(&[vec![Some(1)]], false), failing(&[vec![Some(1)]]));
        for (changed, copied) in [(rows.clone(), error.clone()), (error, rows)] {
            let output = MergeOutputExec::try_new(changed, copied).unwrap();
            let rows = output.execute(0, Arc::default()).unwrap();
            let error = rows.try_collect::<Vec<_>>().await.unwrap_err().to_string();
            assert!(error.contains("Divide by zero"), "{error}");
        }
    }

    /// The exchange and the parts have to agree for each type of the file column.
    #[tokio::test]
    async fn a_file_gets_the_partition_of_its_changed_rows() {
        let files: Vec<String> = (0..40)
            .map(|n| format!("memory:///part={n}/file"))
            .collect();
        let rows: StoredRows = files.iter().map(|file| (file.clone(), 7)).collect();
        let text: ArrayRef = Arc::new(StringViewArray::from_iter_values(&files));
        let dictionary = DataType::Dictionary(Box::new(DataType::UInt16), Box::new(DataType::Utf8));
        for data_type in [DataType::Utf8, DataType::Utf8View, dictionary] {
            let batch =
                RecordBatch::try_from_iter([("path", cast(&text, &data_type).unwrap())]).unwrap();
            let source =
                MemorySourceConfig::try_new_exec(&[vec![batch.clone()]], batch.schema(), None)
                    .unwrap();
            let path = col("path", &batch.schema()).unwrap();
            let by_file = Partitioning::Hash(vec![path.clone()], 5);
            let validated = |input| -> Arc<dyn ExecutionPlan> {
                Arc::new(MergeValidationExec::new(
                    input,
                    path.clone(),
                    Arc::new("path".into()),
                    Arc::new("ordinal".into()),
                ))
            };
            let exchange: Arc<dyn ExecutionPlan> =
                Arc::new(RepartitionExec::try_new(source.clone(), by_file).unwrap());

            let parts = rows_by_partition(&validated(exchange.clone()), &rows).unwrap();

            assert_eq!(parts.len(), 5);
            for (partition, part) in parts.iter().enumerate() {
                let batches = exchange.execute(partition, Arc::default()).unwrap();
                let batches: Vec<RecordBatch> = batches.try_collect().await.unwrap();
                let mut expected: Vec<String> = Vec::new();
                for batch in &batches {
                    let paths = cast(batch.column(0), &DataType::Utf8).unwrap();
                    expected.extend(paths.as_string::<i32>().iter().map(|p| p.unwrap().into()));
                }
                let mut actual: Vec<String> = part.files().map(Into::into).collect();
                actual.sort_unstable();
                expected.sort_unstable();
                assert_eq!(actual, expected, "{data_type}");
                assert!(part.files().all(|file| part.of_file(file) == [7]));
            }

            // Without the exchange all rows are in one partition.
            let parts = rows_by_partition(&validated(source), &rows).unwrap();
            assert!(parts == [rows.clone()]);
        }
    }

    #[test]
    fn files_are_spread_if_the_changed_rows_have_no_exchange_by_file() {
        let rows: StoredRows = ["a", "b", "c"].map(|file| (file, 1)).into_iter().collect();
        let parts = rows_by_partition(&numbers(&[vec![], vec![]], false), &rows).unwrap();
        let files = |part: &StoredRows| {
            let mut files: Vec<String> = part.files().map(Into::into).collect();
            files.sort_unstable();
            files
        };
        assert_eq!(
            parts.iter().map(files).collect::<Vec<_>>(),
            [vec!["a", "c"], vec!["b"]]
        );
    }
}
