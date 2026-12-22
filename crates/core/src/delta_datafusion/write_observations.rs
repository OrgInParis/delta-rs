//! Native mutation observations that must return from distributed execution.
//!
//! File removals depend on merge barriers, while operation metrics depend on
//! observers. Transport preserves each node's identity across stage rewrites.
//! The distributed scheduler must supply only accepted attempts. Delta retains
//! ownership of collecting/restoring these observations and of the later commit.
use std::collections::{BTreeMap, BTreeSet, HashSet, btree_map::Entry};
use std::mem::discriminant;
use std::sync::Arc;

use datafusion::common::{
    DataFusionError, Result,
    tree_node::{TreeNode, TreeNodeRecursion},
};
use datafusion::physical_plan::{
    ExecutionPlan,
    metrics::{MetricValue, MetricsSet},
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::physical::MetricObserverExec;
use crate::operations::merge::barrier::MergeBarrierExec;

/// What one node observed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum Observation {
    Counts(BTreeMap<String, usize>),
    RewrittenFiles(BTreeSet<String>),
}

impl Observation {
    /// Add what another execution of the same node observed.
    fn add(&mut self, other: Self) -> Result<()> {
        match (self, other) {
            (Self::Counts(total), Self::Counts(counts)) => {
                for (name, count) in counts {
                    let value = total.entry(name).or_default();
                    *value = value
                        .checked_add(count)
                        .ok_or_else(|| invalid("counter overflow"))?;
                }
                Ok(())
            }
            (Self::RewrittenFiles(total), Self::RewrittenFiles(files)) => {
                total.extend(files);
                Ok(())
            }
            (Self::Counts(_), Self::RewrittenFiles(_))
            | (Self::RewrittenFiles(_), Self::Counts(_)) => {
                Err(invalid("node identity changed observation kind"))
            }
        }
    }

    /// Whether the node has not observed a row or a file.
    fn is_empty(&self) -> bool {
        match self {
            Self::Counts(counts) => counts.values().all(|count| *count == 0),
            Self::RewrittenFiles(files) => files.is_empty(),
        }
    }
}

/// Exact observations from one or more accepted task attempts. This is internal
/// execution transport, not a write policy or a customer-facing operation type.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteObservations(BTreeMap<Uuid, Observation>);

fn invalid(message: impl std::fmt::Display) -> DataFusionError {
    DataFusionError::Execution(format!("Delta write observations: {message}"))
}

/// Visit each node of `plan` once. A DataFusion plan may share a node in several branches, and
/// the counters of a shared node already cover all its executions.
fn for_each_node(
    plan: &Arc<dyn ExecutionPlan>,
    mut visit: impl FnMut(&Arc<dyn ExecutionPlan>) -> Result<()>,
) -> Result<()> {
    let mut seen = HashSet::new();
    plan.apply(|node| {
        if !seen.insert(Arc::as_ptr(node).cast::<()>()) {
            return Ok(TreeNodeRecursion::Jump);
        }
        visit(node)?;
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

impl WriteObservations {
    /// Snapshot the actual executed stage plan after all its streams finish.
    pub fn capture(plan: &Arc<dyn ExecutionPlan>) -> Result<Self> {
        let mut observations = Self::default();
        for_each_node(plan, |node| {
            if let Some(observer) = node.downcast_ref::<MetricObserverExec>() {
                let mut counts = Observation::Counts(BTreeMap::new());
                for metric in observer.metrics().iter().flat_map(MetricsSet::iter) {
                    let MetricValue::Count { name, count } = metric.value() else {
                        return Err(invalid("unexpected native observer metric kind"));
                    };
                    let count = BTreeMap::from([(name.to_string(), count.value())]);
                    counts.add(Observation::Counts(count))?;
                }
                observations.observe(observer.observation_id(), counts)?;
            } else if let Some(barrier) = node.downcast_ref::<MergeBarrierExec>() {
                let survivors = barrier.survivors();
                let files = survivors.iter().map(|path| path.key().clone()).collect();
                observations
                    .observe(barrier.observation_id(), Observation::RewrittenFiles(files))?;
            }
            Ok(())
        })?;
        Ok(observations)
    }

    fn observe(&mut self, id: Uuid, observation: Observation) -> Result<()> {
        match self.0.entry(id) {
            Entry::Vacant(entry) => {
                entry.insert(observation);
                Ok(())
            }
            Entry::Occupied(mut entry) => entry.get_mut().add(observation),
        }
    }

    /// Combine accepted partition results. Counters add; rewritten files form a
    /// set. This does not select winning attempts or perform any I/O.
    pub fn merge(&mut self, other: Self) -> Result<()> {
        other
            .0
            .into_iter()
            .try_for_each(|(id, observation)| self.observe(id, observation))
    }

    /// Restore into the original, unexecuted operation plan before its native
    /// builder reads counters and determines removals. Validate every identity
    /// before changing any node; consumed ownership prevents accidental reuse.
    pub fn restore(self, plan: &Arc<dyn ExecutionPlan>) -> Result<()> {
        let nodes = Self::capture(plan)?.0;
        let has_place_for = |(id, observation): (&Uuid, &Observation)| {
            nodes.get(id).is_some_and(|node| {
                node.is_empty() && discriminant(node) == discriminant(observation)
            })
        };
        if nodes.len() != self.0.len() || !self.0.iter().all(has_place_for) {
            return Err(invalid(
                "missing, foreign, or already-executed observation node",
            ));
        }
        for_each_node(plan, |node| {
            if let Some(observer) = node.downcast_ref::<MetricObserverExec>()
                && let Some(Observation::Counts(counts)) = self.0.get(&observer.observation_id())
            {
                observer.restore_counts(counts);
            } else if let Some(barrier) = node.downcast_ref::<MergeBarrierExec>()
                && let Some(Observation::RewrittenFiles(files)) =
                    self.0.get(&barrier.observation_id())
            {
                let survivors = barrier.survivors();
                for file in files {
                    survivors.insert(file.clone());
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

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_schema::{DataType, Field, Schema};
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_plan::{
        collect, empty::EmptyExec, metrics::MetricBuilder, placeholder_row::PlaceholderRowExec,
        union::UnionExec,
    };
    use datafusion::prelude::SessionContext;

    use crate::delta_datafusion::physical::MetricObserverFunction;

    /// A plan with an observer and a merge barrier, which have the identities `ids`.
    fn plan(ids: [Uuid; 2]) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![Field::new("file", DataType::Utf8, false)]));
        let input = || Arc::new(EmptyExec::new(Arc::clone(&schema))) as Arc<dyn ExecutionPlan>;
        let observer = MetricObserverExec::new("observer".into(), input(), |_, _| {});
        let barrier = MergeBarrierExec::new(
            input(),
            Arc::new("file".into()),
            Arc::new(Column::new("file", 0)),
        );
        UnionExec::try_new(vec![
            Arc::new(observer.with_observation_id(ids[0])),
            Arc::new(barrier.with_observation_id(ids[1])),
        ])
        .unwrap()
    }

    fn observed(ids: [Uuid; 2], counts: &[(&str, usize)], files: &[&str]) -> WriteObservations {
        let counts = counts.iter().map(|(name, n)| (name.to_string(), *n));
        let files = files.iter().map(|file| file.to_string());
        WriteObservations(BTreeMap::from([
            (ids[0], Observation::Counts(counts.collect())),
            (ids[1], Observation::RewrittenFiles(files.collect())),
        ]))
    }

    fn ids() -> [Uuid; 2] {
        [Uuid::new_v4(), Uuid::new_v4()]
    }

    #[test]
    fn a_plan_takes_the_sum_of_all_partitions() {
        let ids = ids();
        let mut total = WriteObservations::default();
        assert!(total.is_empty());
        for partition in [
            observed(ids, &[("rows", 2)], &["b", "a"]),
            observed(ids, &[("rows", 3), ("files", 1)], &["c", "a"]),
        ] {
            let bytes = serde_json::to_vec(&partition).unwrap();
            total
                .merge(serde_json::from_slice(&bytes).unwrap())
                .unwrap();
        }
        assert!(!total.is_empty());

        let plan = plan(ids);
        total.restore(&plan).unwrap();

        let expected = observed(ids, &[("rows", 5), ("files", 1)], &["a", "b", "c"]);
        assert_eq!(WriteObservations::capture(&plan).unwrap(), expected);
    }

    #[test]
    fn a_node_that_branches_share_is_counted_once() {
        let ids = ids();
        let shared = plan(ids);
        let observations = observed(ids, &[("rows", 7)], &["a"]);
        observations.clone().restore(&shared).unwrap();

        let both = UnionExec::try_new(vec![Arc::clone(&shared), shared]).unwrap();

        assert_eq!(WriteObservations::capture(&both).unwrap(), observations);
    }

    #[test]
    fn copies_of_a_node_are_added() {
        let ids = ids();
        let [first, second] = [plan(ids), plan(ids)];
        for (copy, rows) in [(&first, 7), (&second, 1)] {
            observed(ids, &[("rows", rows)], &["a"])
                .restore(copy)
                .unwrap();
        }

        let both = UnionExec::try_new(vec![first, second]).unwrap();

        assert_eq!(
            WriteObservations::capture(&both).unwrap(),
            observed(ids, &[("rows", 8)], &["a"])
        );
    }

    #[test]
    fn a_plan_refuses_observations_of_other_nodes() {
        let ids @ [observer, barrier] = ids();
        let executed = |counts: &[(&str, usize)], files: &[&str]| {
            let plan = plan(ids);
            observed(ids, counts, files).restore(&plan).unwrap();
            plan
        };
        let mut surplus = observed(ids, &[("rows", 1)], &[]);
        surplus.0.insert(
            Uuid::new_v4(),
            Observation::RewrittenFiles(BTreeSet::default()),
        );

        for (plan, observations) in [
            (plan(ids), WriteObservations::default()),
            (plan(ids), surplus),
            (
                plan(ids),
                observed([observer, Uuid::new_v4()], &[("rows", 1)], &["a"]),
            ),
            // The kinds of the two nodes are exchanged.
            (
                plan(ids),
                observed([barrier, observer], &[("rows", 1)], &["a"]),
            ),
            (
                executed(&[("rows", 1)], &[]),
                observed(ids, &[("rows", 1)], &["a"]),
            ),
            (executed(&[], &["a"]), observed(ids, &[("rows", 1)], &["a"])),
        ] {
            let before = WriteObservations::capture(&plan).unwrap();
            let error = observations.restore(&plan).unwrap_err();
            assert_eq!(
                error.strip_backtrace(),
                "Execution error: Delta write observations: missing, foreign, or already-executed \
                 observation node"
            );
            assert_eq!(WriteObservations::capture(&plan).unwrap(), before);
        }
    }

    #[test]
    fn a_node_that_observed_nothing_can_be_restored() {
        let ids = ids();
        let plan = plan(ids);
        observed(ids, &[("rows", 0)], &[]).restore(&plan).unwrap();

        observed(ids, &[("rows", 4)], &["a"])
            .restore(&plan)
            .unwrap();

        assert_eq!(
            WriteObservations::capture(&plan).unwrap(),
            observed(ids, &[("rows", 4)], &["a"])
        );
    }

    #[test]
    fn observations_that_do_not_fit_together_are_refused() {
        let ids @ [observer, barrier] = ids();
        for (first, second, expected) in [
            (
                observed(ids, &[("rows", usize::MAX)], &[]),
                observed(ids, &[("rows", 1)], &[]),
                "counter overflow",
            ),
            (
                observed(ids, &[], &[]),
                observed([barrier, observer], &[], &[]),
                "node identity changed observation kind",
            ),
        ] {
            let mut total = first;
            assert_eq!(
                total.merge(second).unwrap_err().strip_backtrace(),
                format!("Execution error: Delta write observations: {expected}")
            );
        }
    }

    #[tokio::test]
    async fn an_observer_may_only_count() {
        let schema = Arc::new(Schema::empty());
        let measure_time: MetricObserverFunction = |_, metrics| {
            MetricBuilder::new(metrics).elapsed_compute(0);
        };
        let input = Arc::new(PlaceholderRowExec::new(schema));
        let plan: Arc<dyn ExecutionPlan> = Arc::new(MetricObserverExec::new(
            "observer".into(),
            input,
            measure_time,
        ));
        collect(Arc::clone(&plan), SessionContext::new().task_ctx())
            .await
            .unwrap();

        assert_eq!(
            WriteObservations::capture(&plan)
                .unwrap_err()
                .strip_backtrace(),
            "Execution error: Delta write observations: unexpected native observer metric kind"
        );
    }
}
