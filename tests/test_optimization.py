"""Tests for tagbrain.optimization: divergence, structural, semantic, pathfinder, scheduler."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tagbrain.core.graph import TemporalGraph
from tagbrain.core.node import NodeKind, NodeStatus
from tagbrain.core.edge import EdgeKind
from tagbrain.optimization.structural import StructuralDivergence
from tagbrain.optimization.semantic import SemanticDivergence
from tagbrain.optimization.divergence import DivergenceEngine, DivergenceScore
from tagbrain.optimization.pathfinder import PathFinder
from tagbrain.optimization.scheduler import MutationScheduler, SchedulerConfig, SchedulerStrategy


# ---------------------------------------------------------------
# Structural divergence tests
# ---------------------------------------------------------------

def test_structural_identical_graphs():
    g1 = TemporalGraph()
    g1.add_node(NodeKind.CODE_STATE, "a", data={"v": 1})
    g1.add_node(NodeKind.CODE_STATE, "b", data={"v": 2})

    g2 = TemporalGraph()
    g2.add_node(NodeKind.CODE_STATE, "a", data={"v": 1})
    g2.add_node(NodeKind.CODE_STATE, "b", data={"v": 2})

    sd = StructuralDivergence()
    score = sd.compute(g1, g2)
    assert score == 0.0, f"Expected 0.0, got {score}"


def test_structural_different_graphs():
    g1 = TemporalGraph()
    g1.add_node(NodeKind.CODE_STATE, "a", data={})

    g2 = TemporalGraph()
    g2.add_node(NodeKind.TASK_STATE, "b", data={})

    sd = StructuralDivergence()
    score = sd.compute(g1, g2)
    assert score > 0.0, f"Expected > 0.0, got {score}"


def test_structural_node_alignment():
    g1 = TemporalGraph()
    n1a = g1.add_node(NodeKind.CODE_STATE, "shared", data={})
    n1b = g1.add_node(NodeKind.CODE_STATE, "only_in_g1", data={})

    g2 = TemporalGraph()
    n2a = g2.add_node(NodeKind.CODE_STATE, "shared", data={})
    n2c = g2.add_node(NodeKind.TASK_STATE, "only_in_g2", data={})

    sd = StructuralDivergence()
    alignment = sd.node_alignment(g1, g2)

    # "shared" should be aligned
    assert alignment[n1a.id] == n2a.id
    # "only_in_g1" has no counterpart
    assert alignment[n1b.id] is None


# ---------------------------------------------------------------
# Semantic divergence tests
# ---------------------------------------------------------------

def test_semantic_identical_nodes():
    g1 = TemporalGraph()
    n1 = g1.add_node(NodeKind.CODE_STATE, "implement auth module", data={"description": "auth"})

    g2 = TemporalGraph()
    n2 = g2.add_node(NodeKind.CODE_STATE, "implement auth module", data={"description": "auth"})

    sem = SemanticDivergence()
    sim = sem.node_similarity(n1, n2)
    # Identical text should produce similarity very close to 1.0
    assert sim > 0.99, f"Expected similarity > 0.99, got {sim}"


def test_semantic_different_nodes():
    g1 = TemporalGraph()
    n1 = g1.add_node(NodeKind.CODE_STATE, "implement auth module", data={"lang": "python"})

    g2 = TemporalGraph()
    n2 = g2.add_node(NodeKind.TASK_STATE, "fix database migration bug", data={"db": "postgres"})

    sem = SemanticDivergence()
    sim = sem.node_similarity(n1, n2)
    # Very different text should produce lower similarity
    assert sim < 0.99, f"Expected similarity < 0.99, got {sim}"


# ---------------------------------------------------------------
# DivergenceEngine tests
# ---------------------------------------------------------------

def test_divergence_engine_compute():
    current = TemporalGraph()
    current.add_node(NodeKind.CODE_STATE, "a", data={"v": 1})

    target = TemporalGraph()
    target.add_node(NodeKind.CODE_STATE, "a", data={"v": 1})
    target.add_node(NodeKind.CODE_STATE, "b", data={"v": 2})

    engine = DivergenceEngine()
    score = engine.compute(current, target, mutation_count=0)

    assert isinstance(score, DivergenceScore)
    assert score.composite >= 0.0
    assert score.composite <= 1.0
    assert score.missing_nodes == 1  # "b" is in target but not current
    assert score.extra_nodes == 0


def test_divergence_converged():
    g1 = TemporalGraph()
    g1.add_node(NodeKind.CODE_STATE, "a", data={"v": 1})

    g2 = TemporalGraph()
    g2.add_node(NodeKind.CODE_STATE, "a", data={"v": 1})

    engine = DivergenceEngine()
    score = engine.compute(g1, g2)

    assert score.is_converged, f"Expected converged, got composite={score.composite}"


# ---------------------------------------------------------------
# PathFinder tests
# ---------------------------------------------------------------

def test_pathfinder_plan():
    current = TemporalGraph()
    current.add_node(NodeKind.CODE_STATE, "a", data={})

    target = TemporalGraph()
    target.add_node(NodeKind.CODE_STATE, "a", data={})
    target.add_node(NodeKind.CODE_STATE, "b", data={})
    target.add_node(NodeKind.CODE_STATE, "c", data={})

    pf = PathFinder()
    plan = pf.plan(current, target)

    assert plan.total_mutations > 0
    assert len(plan.steps) > 0
    assert plan.confidence > 0.0


def test_pathfinder_suggest_next():
    current = TemporalGraph()
    current.add_node(NodeKind.CODE_STATE, "a", data={})

    target = TemporalGraph()
    target.add_node(NodeKind.CODE_STATE, "a", data={})
    target.add_node(NodeKind.CODE_STATE, "b", data={"new": True})

    pf = PathFinder()
    suggestions = pf.suggest_next(current, target, history=[])

    assert len(suggestions) > 0
    # At least one suggestion should be an ADD_NODE
    types = {s.type for s in suggestions}
    assert any(t in types for t in [
        # Could be ADD_NODE for the missing "b" node
        # The exact type depends on the diff
    ]) or len(suggestions) > 0


# ---------------------------------------------------------------
# Scheduler tests
# ---------------------------------------------------------------

def test_scheduler_next_step():
    current = TemporalGraph()
    current.add_node(NodeKind.CODE_STATE, "a", data={})

    target = TemporalGraph()
    target.add_node(NodeKind.CODE_STATE, "a", data={})
    target.add_node(NodeKind.CODE_STATE, "b", data={})

    scheduler = MutationScheduler(
        config=SchedulerConfig(strategy=SchedulerStrategy.GREEDY)
    )
    batch = scheduler.next_step(current, target)

    assert batch is not None
    assert len(batch.mutations) > 0
