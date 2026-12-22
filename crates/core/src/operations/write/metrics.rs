use std::sync::Arc;

use async_trait::async_trait;
use datafusion::common::Result as DataFusionResult;
use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion::logical_expr::{LogicalPlan, UserDefinedLogicalNode};
use datafusion::physical_plan::{ExecutionPlan, metrics::MetricBuilder};
use datafusion::{
    catalog::Session,
    physical_planner::{ExtensionPlanner, PhysicalPlanner},
};

use crate::delta_datafusion::{
    logical::MetricObserver,
    physical::{MetricObserverExec, MetricObserverFunction},
};

pub(crate) const SOURCE_COUNT_ID: &str = "write_source_count";
pub(crate) const SOURCE_COUNT_METRIC: &str = "num_source_rows";

#[derive(Clone, Debug)]
pub(crate) struct WriteMetricExtensionPlanner {}

impl WriteMetricExtensionPlanner {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {})
    }
}

#[async_trait]
impl ExtensionPlanner for WriteMetricExtensionPlanner {
    async fn plan_extension(
        &self,
        _planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        _logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        _session_state: &dyn Session,
        _planning_ctx: &PhysicalPlanningContext,
    ) -> DataFusionResult<Option<Arc<dyn ExecutionPlan>>> {
        if let Some(observer) = node.as_any().downcast_ref::<MetricObserver>()
            && let Some(update) = metric_observer(&observer.id)
        {
            return Ok(Some(MetricObserverExec::try_new(
                observer.id.clone(),
                physical_inputs,
                update,
            )?));
        }
        Ok(None)
    }
}

/// The function behind an observer of this operation, for the planner and for decoded plans.
pub(crate) fn metric_observer(id: &str) -> Option<MetricObserverFunction> {
    (id == SOURCE_COUNT_ID).then_some(|batch, metrics| {
        MetricBuilder::new(metrics)
            .global_counter(SOURCE_COUNT_METRIC)
            .add(batch.num_rows());
    })
}
