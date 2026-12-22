//! Spreads the rows of one write over as many writers as their volume justifies.
//!
//! A single writer is limited by the column that takes longest to encode, so a large write needs
//! several. Each writer closes at least one file of its own, so a small write must not have more
//! than one. [`WriterLanes`] therefore starts with one lane, which is the stream of one writer,
//! and opens the next one after every further `bytes_per_lane` bytes of rows.

use std::sync::Arc;

use arrow_array::cast::AsArray as _;
use arrow_array::{Array, RecordBatch};
use arrow_schema::{DataType, SchemaRef};
use datafusion::common::Result;
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt as _, stream};
use tokio::sync::{Mutex, OwnedSemaphorePermit, Semaphore, mpsc};
use tokio::task::JoinSet;

use crate::errors::{DeltaResult, DeltaTableError};

/// How many lanes a write can have, and when it opens them.
#[derive(Debug, Clone, Copy)]
pub(super) struct LaneLimits {
    /// The most lanes that are open at the same time. An input with rows always gets one.
    pub(super) lanes: usize,
    /// The bytes of rows after which an input gets a further lane. Without it, each input has a
    /// single lane.
    pub(super) bytes_per_lane: Option<usize>,
    /// The batches that wait for the writers of one input.
    pub(super) queued_batches: usize,
}

/// The lanes of one write.
///
/// The lanes of one input share its rows: a batch goes to the next writer that asks for one. An
/// input with a single lane keeps its order.
#[derive(Debug)]
pub(super) struct WriterLanes {
    opened: mpsc::UnboundedReceiver<SendableRecordBatchStream>,
    /// One task for each input. They stop when this value is dropped.
    inputs: JoinSet<()>,
}

impl WriterLanes {
    pub(super) fn new(inputs: Vec<SendableRecordBatchStream>, limits: LaneLimits) -> Self {
        let (opener, opened) = mpsc::unbounded_channel();
        let permits = Arc::new(Semaphore::new(limits.lanes));
        let mut tasks = JoinSet::new();
        for input in inputs {
            tasks.spawn(distribute(input, opener.clone(), permits.clone(), limits));
        }
        Self {
            opened,
            inputs: tasks,
        }
    }

    /// The next lane as soon as it is needed, or `None` once all rows are in a lane.
    pub(super) async fn next(&mut self) -> DeltaResult<Option<SendableRecordBatchStream>> {
        if let Some(lane) = self.opened.recv().await {
            return Ok(Some(lane));
        }
        // All inputs have ended. One that panicked looks like one without further rows.
        while let Some(input) = self.inputs.join_next().await {
            input.map_err(|error| {
                DeltaTableError::generic(format!("an input of the write failed: {error}"))
            })?;
        }
        Ok(None)
    }

    #[cfg(test)]
    pub(super) fn input_count(&self) -> usize {
        self.inputs.len()
    }
}

/// Hand the batches of `input` to its lanes, and open them.
async fn distribute(
    mut input: SendableRecordBatchStream,
    opener: mpsc::UnboundedSender<SendableRecordBatchStream>,
    permits: Arc<Semaphore>,
    limits: LaneLimits,
) {
    let schema = input.schema();
    let (sender, batches) = mpsc::channel(limits.queued_batches.max(1));
    let batches = Arc::new(Mutex::new(batches));
    let mut lanes = 0;
    let mut bytes = 0_usize;
    while let Some(batch) = input.next().await {
        let is_due = limits
            .bytes_per_lane
            .is_some_and(|bytes_per_lane| bytes >= bytes_per_lane.saturating_mul(lanes));
        if lanes == 0 || is_due {
            let permit = permits.clone().try_acquire_owned().ok();
            if lanes == 0 || permit.is_some() {
                lanes += 1;
                let _ = opener.send(lane(schema.clone(), batches.clone(), permit));
            }
        }
        let has_failed = match &batch {
            Ok(batch) => {
                bytes = bytes.saturating_add(batch_bytes(batch));
                false
            }
            Err(_) => true,
        };
        if sender.send(batch).await.is_err() {
            return;
        }
        if has_failed {
            // One writer has the error. The others must not take the end of their lane for the
            // end of the rows, because they would then finish files that no commit will name.
            return std::future::pending().await;
        }
    }
}

/// The stream of one writer. It holds `permit` as long as it is open.
fn lane(
    schema: SchemaRef,
    batches: Arc<Mutex<mpsc::Receiver<Result<RecordBatch>>>>,
    permit: Option<OwnedSemaphorePermit>,
) -> SendableRecordBatchStream {
    let batches = stream::unfold((batches, permit), |(batches, permit)| async move {
        let batch = batches.lock().await.recv().await?;
        Some((batch, (batches, permit)))
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, batches))
}

/// The bytes of the rows in `batch`. The buffers of its arrays can be larger, because a slice
/// shares them with the array that it was taken from.
fn batch_bytes(batch: &RecordBatch) -> usize {
    batch.columns().iter().map(array_bytes).sum()
}

fn array_bytes(array: &Arc<dyn Array>) -> usize {
    let views = array.len() * size_of::<u128>();
    match array.data_type() {
        DataType::Utf8View => views + array.as_string_view().total_buffer_bytes_used(),
        DataType::BinaryView => views + array.as_binary_view().total_buffer_bytes_used(),
        _ => array
            .to_data()
            .get_slice_memory_size()
            .unwrap_or_else(|_| array.get_array_memory_size()),
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use arrow_array::{BinaryViewArray, Int64Array, StringArray, StringViewArray};
    use arrow_schema::{Field, Schema};
    use datafusion::error::DataFusionError;

    use super::*;

    /// The bytes of a batch of [`ids`].
    const BATCH_BYTES: usize = 8 * 8;

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]))
    }

    /// `batches` batches with eight rows each, numbered from `start`.
    fn ids(start: i64, batches: i64) -> Vec<Result<RecordBatch>> {
        (0..batches)
            .map(|batch| {
                let first = start + batch * 8;
                let ids = Int64Array::from_iter_values(first..first + 8);
                Ok(RecordBatch::try_new(schema(), vec![Arc::new(ids)]).unwrap())
            })
            .collect()
    }

    fn input(batches: Vec<Result<RecordBatch>>) -> SendableRecordBatchStream {
        Box::pin(RecordBatchStreamAdapter::new(
            schema(),
            stream::iter(batches),
        ))
    }

    fn limits(lanes: usize, bytes_per_lane: usize) -> LaneLimits {
        LaneLimits {
            lanes,
            bytes_per_lane: Some(bytes_per_lane),
            queued_batches: 1,
        }
    }

    /// The ids that each lane received, with one task for each lane as in a write.
    async fn drain(mut lanes: WriterLanes) -> DeltaResult<Vec<Vec<i64>>> {
        let mut writers = Vec::new();
        while let Some(mut lane) = lanes.next().await? {
            writers.push(tokio::spawn(async move {
                let mut received = Vec::new();
                while let Some(batch) = lane.next().await {
                    let batch = batch.unwrap();
                    let ids = batch
                        .column(0)
                        .as_primitive::<arrow::datatypes::Int64Type>();
                    received.extend(ids.values().iter().copied());
                    tokio::task::yield_now().await;
                }
                received
            }));
        }
        let mut received = Vec::new();
        for writer in writers {
            received.push(writer.await.unwrap());
        }
        Ok(received)
    }

    fn sorted(lanes: &[Vec<i64>]) -> Vec<i64> {
        let mut ids = lanes.concat();
        ids.sort_unstable();
        ids
    }

    #[tokio::test]
    async fn rows_below_the_volume_of_a_lane_stay_in_one_and_in_order() {
        // The eleventh batch arrives after exactly ten batches of volume.
        let lanes = WriterLanes::new(vec![input(ids(0, 10))], limits(4, 10 * BATCH_BYTES));
        let received = drain(lanes).await.unwrap();
        assert_eq!(received, vec![(0..80).collect::<Vec<i64>>()]);

        let lanes = WriterLanes::new(vec![input(ids(0, 11))], limits(4, 10 * BATCH_BYTES));
        let received = drain(lanes).await.unwrap();
        assert_eq!(received.len(), 2);
        assert_eq!(sorted(&received), (0..88).collect::<Vec<i64>>());
    }

    #[tokio::test]
    async fn lanes_open_with_the_volume_up_to_the_limit() {
        for (batches, expected) in [(1, 1), (4, 2), (7, 3), (10, 4), (13, 4), (100, 4)] {
            let lanes = WriterLanes::new(vec![input(ids(0, batches))], limits(4, 3 * BATCH_BYTES));
            let received = drain(lanes).await.unwrap();
            assert_eq!(received.len(), expected, "{batches} batches");
            assert_eq!(
                sorted(&received),
                (0..batches * 8).collect::<Vec<i64>>(),
                "{batches} batches"
            );
        }
    }

    #[tokio::test]
    async fn without_a_volume_an_input_has_one_lane() {
        let limits = LaneLimits {
            lanes: 4,
            bytes_per_lane: None,
            queued_batches: 1,
        };
        let received = drain(WriterLanes::new(vec![input(ids(0, 50))], limits))
            .await
            .unwrap();
        assert_eq!(received, vec![(0..400).collect::<Vec<i64>>()]);
    }

    #[tokio::test]
    async fn an_input_without_rows_opens_no_lane() {
        let lanes = WriterLanes::new(vec![input(vec![])], limits(4, BATCH_BYTES));
        assert!(drain(lanes).await.unwrap().is_empty());
        let lanes = WriterLanes::new(vec![], limits(4, BATCH_BYTES));
        assert!(drain(lanes).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn an_input_can_use_the_lanes_that_others_do_not_need() {
        // Two of four inputs have rows, and only the first one has many.
        let inputs = vec![
            input(ids(0, 30)),
            input(vec![]),
            input(ids(1000, 1)),
            input(vec![]),
        ];
        let received = drain(WriterLanes::new(inputs, limits(4, BATCH_BYTES)))
            .await
            .unwrap();
        // The lane of the short input is free again once its writer has taken its only batch, so
        // the long input can also get a fourth one.
        let of_long_input = received
            .iter()
            .filter(|lane| lane.first().is_some_and(|id| *id < 1000))
            .count();
        assert!((3..=4).contains(&of_long_input), "{received:?}");
        assert_eq!(
            sorted(&received),
            (0..240).chain(1000..1008).collect::<Vec<i64>>()
        );
    }

    #[tokio::test]
    async fn every_input_with_rows_has_a_lane() {
        let inputs = (0..3)
            .map(|index| input(ids(index * 100, 2)))
            .collect::<Vec<_>>();
        let received = drain(WriterLanes::new(inputs, limits(1, usize::MAX)))
            .await
            .unwrap();
        assert_eq!(received.len(), 3);
        assert_eq!(
            sorted(&received),
            (0..16)
                .chain(100..116)
                .chain(200..216)
                .collect::<Vec<i64>>()
        );
    }

    #[tokio::test]
    async fn the_error_of_an_input_ends_no_other_lane() {
        let mut batches = ids(0, 1);
        batches.push(Err(DataFusionError::Execution(String::from("read failed"))));
        batches.extend(ids(8, 1));
        let mut lanes = WriterLanes::new(vec![input(batches)], limits(2, BATCH_BYTES));
        let mut first = lanes.next().await.unwrap().unwrap();
        assert_eq!(first.next().await.unwrap().unwrap().num_rows(), 8);
        let mut second = lanes.next().await.unwrap().unwrap();
        let error = second.next().await.unwrap().unwrap_err();
        assert!(error.to_string().contains("read failed"), "{error}");
        let end = tokio::time::timeout(Duration::from_millis(50), first.next()).await;
        assert!(end.is_err(), "the lane must stay open: {end:?}");
    }

    #[tokio::test]
    async fn an_input_that_panics_is_an_error() {
        let failing = stream::iter(ids(0, 1)).chain(stream::once(async {
            panic!("the operator panicked");
        }));
        let input: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(schema(), failing));
        let error = drain(WriterLanes::new(vec![input], limits(2, usize::MAX)))
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("the operator panicked"),
            "{error}"
        );
    }

    #[test]
    fn a_batch_has_the_bytes_of_its_rows() {
        let text = "a value that is longer than the view";
        let long = StringArray::from_iter_values(std::iter::repeat_n(text, 1000));
        let views = StringViewArray::from_iter_values(std::iter::repeat_n(text, 1000));
        let binary = BinaryViewArray::from_iter_values(std::iter::repeat_n(text, 1000));
        let batch = RecordBatch::try_from_iter([
            ("long", Arc::new(long) as Arc<dyn Array>),
            ("views", Arc::new(views)),
            ("binary", Arc::new(binary)),
        ])
        .unwrap()
        .slice(500, 10);
        let values = 10 * text.len();
        let offsets = 11 * 4;
        let view_words = 10 * 16;
        assert_eq!(
            batch_bytes(&batch),
            (values + offsets) + 2 * (values + view_words)
        );
    }
}
