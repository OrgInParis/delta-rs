//! Runs plans like another process: from their encoded form, and in a session of its own.

use std::sync::{Arc, Mutex};

use datafusion::catalog::Session;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::SessionState;
use datafusion::physical_plan::{ExecutionPlan, collect, displayable};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_proto::physical_plan::AsExecutionPlan as _;
use datafusion_proto::protobuf::PhysicalPlanNode;

use crate::DeltaResult;
use crate::delta_datafusion::create_session;
use crate::delta_datafusion::physical_codec::DeltaExecutionCodec;
use crate::delta_datafusion::write_observations::WriteObservations;
use crate::kernel::Action;
use crate::operations::write::execution::{
    WriteExecution, WriteExecutionPlanMetrics, WriteExecutor, WriteSinkConfig,
};
use crate::operations::write::physical::{DeltaWriteExec, decode_write_result};

/// `plan` as the process with `context` gets it.
pub(crate) fn transported(
    plan: Arc<dyn ExecutionPlan>,
    context: &SessionContext,
) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    let node = PhysicalPlanNode::try_from_physical_plan(plan, &DeltaExecutionCodec)?;
    let bytes = prost::Message::encode_to_vec(&node);
    let node: PhysicalPlanNode = prost::Message::decode(bytes.as_slice())
        .map_err(|error| DataFusionError::External(Box::new(error)))?;
    node.try_into_physical_plan(context.task_ctx().as_ref(), &DeltaExecutionCodec)
}

/// Writes the files of an operation in another process.
#[derive(Debug, Default)]
pub(crate) struct OtherProcess {
    /// The plans that it received, as text.
    pub(crate) plans: Mutex<Vec<String>>,
}

impl OtherProcess {
    /// A session with `target_partitions` that hands its writes over to `self`.
    pub(crate) fn session(self: &Arc<Self>, target_partitions: usize) -> SessionState {
        let mut state = create_session().state();
        let config = state.config_mut();
        config.options_mut().execution.target_partitions = target_partitions;
        config.set_extension(Arc::new(WriteExecution(self.clone())));
        state
    }
}

#[async_trait::async_trait]
impl WriteExecutor for OtherProcess {
    async fn execute(
        &self,
        _: &dyn Session,
        plan: Arc<dyn ExecutionPlan>,
        config: WriteSinkConfig,
        contains_cdc: bool,
    ) -> DeltaResult<(Vec<Action>, WriteExecutionPlanMetrics)> {
        let write = Arc::new(DeltaWriteExec::try_new(plan.clone(), config, contains_cdc)?);
        let context = SessionContext::new_with_config(SessionConfig::new());
        let received = transported(write, &context)?;
        let text = displayable(received.as_ref()).indent(true).to_string();
        self.plans.lock().unwrap().push(text);

        let mut actions = Vec::new();
        let mut metrics = WriteExecutionPlanMetrics::default();
        for batch in collect(received.clone(), context.task_ctx()).await? {
            let (written, times) = decode_write_result(&batch)?;
            actions.extend(written);
            metrics.scan_time_ms = metrics.scan_time_ms.max(times.scan_time_ms);
            metrics.write_time_ms = metrics.write_time_ms.max(times.write_time_ms);
        }
        WriteObservations::capture(&received)?.restore(&plan)?;
        Ok((actions, metrics))
    }
}
