"""Tests for tagbrain.targets: fixed, evolving, decomposer."""

import sys
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tagbrain.core.graph import TemporalGraph
from tagbrain.core.node import NodeKind, NodeStatus
from tagbrain.core.edge import EdgeKind
from tagbrain.core.mutation import Mutation, MutationType
from tagbrain.targets.fixed_target import FixedTarget
from tagbrain.targets.evolving_target import EvolvingTarget, EvolutionConstraints
from tagbrain.targets.decomposer import TaskDecomposer, TaskSpec, DecompositionResult


# ---------------------------------------------------------------
# FixedTarget tests
# ---------------------------------------------------------------

def test_fixed_target():
    g = TemporalGraph()
    g.add_node(NodeKind.TASK_STATE, "root", data={"role": "root"})

    ft = FixedTarget(g)
    assert ft.is_mutable() is False
    assert ft.divergence_from_original() == 0.0

    target = ft.get_target()
    assert target is g
    assert ft.frozen_at is not None


# ---------------------------------------------------------------
# EvolvingTarget tests
# ---------------------------------------------------------------

def test_evolving_target_refine():
    g = TemporalGraph()
    # Add several nodes so that evolving one causes < max_drift relative change
    n = g.add_node(NodeKind.TASK_STATE, "root", data={"role": "root"})
    n2 = g.add_node(NodeKind.TASK_STATE, "step_a", data={"role": "subtask"})
    n3 = g.add_node(NodeKind.TASK_STATE, "step_b", data={"role": "subtask"})
    e = g.add_edge(n.id, n2.id, EdgeKind.CONTAINS)
    e2 = g.add_edge(n.id, n3.id, EdgeKind.CONTAINS)
    # Total elements = 3 nodes + 2 edges = 5; evolving 1 node => drift = 1/5 = 0.2

    et = EvolvingTarget(g, constraints=EvolutionConstraints(max_drift=0.5))
    assert et.is_mutable() is True
    assert et.refinement_count == 0

    # Create a mutation to evolve the existing root node
    m = Mutation(
        id=uuid4(),
        type=MutationType.EVOLVE_NODE,
        timestamp=datetime.now(timezone.utc),
        target_id=n.id,
        before_state=None,
        after_state={"data": {"role": "root", "refined": True}, "status": "active"},
    )

    result = et.refine([m], reason="test refinement")
    assert result is True
    assert et.refinement_count == 1


def test_evolving_target_drift_budget():
    g = TemporalGraph()
    g.add_node(NodeKind.TASK_STATE, "root", data={})

    et = EvolvingTarget(g, constraints=EvolutionConstraints(max_drift=0.3))
    initial_budget = et.remaining_drift_budget
    assert initial_budget > 0.0
    assert initial_budget <= 0.3

    # After no refinements, budget should be close to max_drift
    assert abs(initial_budget - 0.3) < 0.01


def test_evolving_target_constraint_violation():
    g = TemporalGraph()
    g.add_node(NodeKind.TASK_STATE, "root", data={})

    et = EvolvingTarget(
        g,
        constraints=EvolutionConstraints(
            max_drift=0.01,  # Very tight drift limit
            max_node_additions=1,
        ),
    )

    # Try to add many nodes -- should exceed the max_node_additions constraint
    mutations = []
    for i in range(5):
        mutations.append(
            Mutation(
                id=uuid4(),
                type=MutationType.ADD_NODE,
                timestamp=datetime.now(timezone.utc),
                target_id=uuid4(),
                after_state={
                    "kind": "task_state",
                    "label": f"new_task_{i}",
                    "data": {},
                    "status": "pending",
                },
            )
        )

    ok, reason = et.can_refine(mutations)
    assert ok is False
    assert "additions" in reason.lower() or "limit" in reason.lower() or "drift" in reason.lower()


# ---------------------------------------------------------------
# TaskDecomposer tests
# ---------------------------------------------------------------

def test_task_decomposer():
    spec = TaskSpec(
        description="Build authentication system",
        subtasks=[
            "Implement login endpoint",
            "Implement logout endpoint",
            "Add JWT token handling",
        ],
        acceptance_criteria=["All endpoints return proper status codes"],
    )

    decomposer = TaskDecomposer()
    result = decomposer.decompose(spec)

    assert isinstance(result, DecompositionResult)
    # 1 root + 3 subtasks + 1 acceptance criterion = 5 nodes
    assert result.target_graph.node_count == 5
    assert "Build authentication system" in result.task_node_mapping
    assert "Implement login endpoint" in result.task_node_mapping
    assert result.estimated_mutations > 0


def test_task_decomposer_dependencies():
    spec = TaskSpec(
        description="Build system",
        subtasks=["setup database", "create API", "write tests"],
        dependencies={
            "create API": ["setup database"],
            "write tests": ["create API"],
        },
    )

    decomposer = TaskDecomposer()
    result = decomposer.decompose(spec)

    # Check that dependency edges exist
    dep_edges = [
        e for e in result.target_graph._edges.values()
        if e.kind == EdgeKind.DEPENDENCY
    ]
    assert len(dep_edges) >= 2  # at least the two dependency edges


def test_task_decomposer_critical_path():
    spec = TaskSpec(
        description="Pipeline",
        subtasks=["step_a", "step_b", "step_c"],
        dependencies={
            "step_b": ["step_a"],
            "step_c": ["step_b"],
        },
    )

    decomposer = TaskDecomposer()
    result = decomposer.decompose(spec)

    # The critical path through step_a -> step_b -> step_c should have length >= 3
    assert len(result.critical_path) >= 3
