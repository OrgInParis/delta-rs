//! Native mutation observations that must return from distributed execution.
//!
//! File removals depend on merge barriers, while operation metrics depend on
//! observers. Transport preserves each node's identity across stage rewrites.
//! The distributed scheduler must supply only accepted attempts. Delta retains
//! ownership of collecting/restoring these observations and of the later commit.
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use datafusion::common::{DataFusionError, Result};
use datafusion::physical_plan::{
    ExecutionPlan,
    metrics::{MetricValue, MetricsSet},
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::physical::MetricObserverExec;
use crate::operations::merge::barrier::MergeBarrierExec;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum Observation {
    Counts(BTreeMap<String, usize>),
    RewrittenFiles(BTreeSet<String>),
}

/// Exact observations from one or more accepted task attempts. This is internal
/// execution transport, not a write policy or a customer-facing operation type.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteObservations(BTreeMap<Uuid, Observation>);

fn invalid(message: impl std::fmt::Display) -> DataFusionError {
    DataFusionError::Execution(format!("Delta write observations: {message}"))
}

fn visit(
    plan: &Arc<dyn ExecutionPlan>,
    seen: &mut HashSet<usize>,
    f: &mut impl FnMut(&Arc<dyn ExecutionPlan>) -> Result<()>,
) -> Result<()> {
    // A DataFusion plan may share the same node in several branches. Its
    // counters already cover its executions; do not count that Arc twice.
    if !seen.insert(Arc::as_ptr(plan) as *const () as usize) {
        return Ok(());
    }
    f(plan)?;
    for child in plan.children() {
        visit(child, seen, f)?;
    }
    Ok(())
}

impl WriteObservations {
    /// Snapshot the actual executed stage plan after all its streams finish.
    pub fn capture(plan: &Arc<dyn ExecutionPlan>) -> Result<Self> {
        let mut out = Self::default();
        visit(plan, &mut HashSet::new(), &mut |node| {
            let observation = if let Some(node) = node.downcast_ref::<MetricObserverExec>() {
                let mut counts = BTreeMap::<String, usize>::new();
                for metric in node.metrics().iter().flat_map(MetricsSet::iter) {
                    if let MetricValue::Count { name, count } = metric.value() {
                        let total = counts.entry(name.to_string()).or_default();
                        *total = total
                            .checked_add(count.value())
                            .ok_or_else(|| invalid("counter overflow"))?;
                    } else {
                        return Err(invalid("unexpected native observer metric kind"));
                    }
                }
                Some((node.observation_id(), Observation::Counts(counts)))
            } else {
                node.downcast_ref::<MergeBarrierExec>().map(|node| {
                    (
                        node.observation_id(),
                        Observation::RewrittenFiles(
                            node.survivors()
                                .iter()
                                .map(|path| path.key().clone())
                                .collect(),
                        ),
                    )
                })
            };
            if let Some((id, observation)) = observation {
                out.merge(Self(BTreeMap::from([(id, observation)])))?;
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// Combine accepted partition results. Counters add; rewritten files form a
    /// set. This does not select winning attempts or perform any I/O.
    pub fn merge(&mut self, other: Self) -> Result<()> {
        use std::collections::btree_map::Entry;
        for (id, observation) in other.0 {
            match self.0.entry(id) {
                Entry::Vacant(entry) => {
                    entry.insert(observation);
                }
                Entry::Occupied(mut entry) => match (entry.get_mut(), observation) {
                    (Observation::Counts(total), Observation::Counts(counts)) => {
                        for (name, count) in counts {
                            let value = total.entry(name).or_default();
                            *value = value
                                .checked_add(count)
                                .ok_or_else(|| invalid("counter overflow"))?;
                        }
                    }
                    (Observation::RewrittenFiles(total), Observation::RewrittenFiles(files)) => {
                        total.extend(files);
                    }
                    _ => return Err(invalid("node identity changed observation kind")),
                },
            }
        }
        Ok(())
    }

    /// Restore into the original, unexecuted operation plan before its native
    /// builder reads counters and determines removals. Validate every identity
    /// before changing any node; consumed ownership prevents accidental reuse.
    pub fn restore(self, plan: &Arc<dyn ExecutionPlan>) -> Result<()> {
        let expected = Self::capture(plan)?;
        if expected.0.len() != self.0.len()
            || expected
                .0
                .iter()
                .any(|(id, current)| match (current, self.0.get(id)) {
                    (Observation::Counts(counts), Some(Observation::Counts(_))) => {
                        counts.values().any(|n| *n != 0)
                    }
                    (Observation::RewrittenFiles(files), Some(Observation::RewrittenFiles(_))) => {
                        !files.is_empty()
                    }
                    _ => true,
                })
        {
            return Err(invalid(
                "missing, foreign, or already-executed observation node",
            ));
        }
        visit(plan, &mut HashSet::new(), &mut |node| {
            if let Some(node) = node.downcast_ref::<MetricObserverExec>() {
                if let Some(Observation::Counts(counts)) = self.0.get(&node.observation_id()) {
                    node.restore_counts(counts);
                }
            } else if let Some(node) = node.downcast_ref::<MergeBarrierExec>() {
                if let Some(Observation::RewrittenFiles(files)) = self.0.get(&node.observation_id())
                {
                    for file in files {
                        node.survivors().insert(file.clone());
                    }
                }
            }
            Ok(())
        })
    }

    /// Whether the stage contains any mutation observations.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
