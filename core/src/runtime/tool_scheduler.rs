//! Generic DAG scheduler for host-declared opaque resources.

use crate::types::ToolExecutionMode;

#[derive(Debug, Clone)]
pub(crate) struct SchedNode {
    pub idx: usize,
    pub tool_name: String,
    pub tool_call_id: String,
    pub args: serde_json::Value,
    pub writes: Vec<String>,
    pub reads: Vec<String>,
}

#[derive(Debug, Default)]
pub(crate) struct DepGraph {
    pub dependents: Vec<Vec<usize>>,
    pub indegree: Vec<usize>,
}

impl DepGraph {
    pub fn build(nodes: &[SchedNode], mode: ToolExecutionMode) -> Self {
        let mut graph = Self {
            dependents: vec![Vec::new(); nodes.len()],
            indegree: vec![0; nodes.len()],
        };
        if mode == ToolExecutionMode::Sequential {
            for index in 1..nodes.len() {
                graph.dependents[index - 1].push(index);
                graph.indegree[index] = 1;
            }
            return graph;
        }
        for later in 1..nodes.len() {
            for earlier in 0..later {
                if resources_conflict(&nodes[earlier], &nodes[later]) {
                    graph.dependents[earlier].push(later);
                    graph.indegree[later] += 1;
                }
            }
        }
        graph
    }
}

fn resources_conflict(left: &SchedNode, right: &SchedNode) -> bool {
    left.writes
        .iter()
        .any(|key| right.writes.contains(key) || right.reads.contains(key))
        || right.writes.iter().any(|key| left.reads.contains(key))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(index: usize, reads: &[&str], writes: &[&str]) -> SchedNode {
        SchedNode {
            idx: index,
            tool_name: "opaque".into(),
            tool_call_id: index.to_string(),
            args: serde_json::json!({}),
            reads: reads.iter().map(ToString::to_string).collect(),
            writes: writes.iter().map(ToString::to_string).collect(),
        }
    }

    #[test]
    fn independent_reads_parallelize() {
        let graph = DepGraph::build(
            &[node(0, &["a"], &[]), node(1, &["b"], &[])],
            ToolExecutionMode::Parallel,
        );
        assert_eq!(graph.indegree, vec![0, 0]);
    }

    #[test]
    fn matching_opaque_resources_serialize() {
        let graph = DepGraph::build(
            &[node(0, &[], &["shared"]), node(1, &["shared"], &[])],
            ToolExecutionMode::Parallel,
        );
        assert_eq!(graph.indegree, vec![0, 1]);
    }

    #[test]
    fn sequential_mode_is_a_full_chain() {
        let graph = DepGraph::build(
            &[node(0, &[], &[]), node(1, &[], &[]), node(2, &[], &[])],
            ToolExecutionMode::Sequential,
        );
        assert_eq!(graph.indegree, vec![0, 1, 1]);
    }
}
