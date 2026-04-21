"""Tests for tagbrain.core: node, edge, mutation, graph."""

import sys
import time
from pathlib import Path
from datetime import datetime, timezone, timedelta
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tagbrain.core.node import Node, NodeKind, NodeStatus, NodeVersion
from tagbrain.core.edge import Edge, EdgeKind, EdgeWeight
from tagbrain.core.mutation import Mutation, MutationBatch, MutationType, GraphDiff
from tagbrain.core.graph import TemporalGraph


# ---------------------------------------------------------------
# Node tests
# ---------------------------------------------------------------

def test_node_creation():
    node = Node(kind=NodeKind.CODE_STATE, label="initial")
    assert node.kind == NodeKind.CODE_STATE
    assert node.label == "initial"
    assert node.current is None
    assert len(node.versions) == 0

    v1 = node.evolve(data={"a": 1}, status=NodeStatus.PENDING)
    assert len(node.versions) == 1
    assert v1.parent_version is None

    v2 = node.evolve(data={"a": 2}, status=NodeStatus.ACTIVE)
    assert len(node.versions) == 2
    assert v2.parent_version == v1.version_id
    assert node.current == v2


def test_node_evolve_status():
    node = Node(kind=NodeKind.TASK_STATE, label="task")
    node.evolve(data={}, status=NodeStatus.PENDING)
    assert node.status == NodeStatus.PENDING

    node.evolve(data={"progress": 50}, status=NodeStatus.ACTIVE)
    assert node.status == NodeStatus.ACTIVE

    node.evolve(data={"progress": 100}, status=NodeStatus.COMPLETED)
    assert node.status == NodeStatus.COMPLETED

    # Evolve without explicit status should carry forward COMPLETED
    node.evolve(data={"progress": 100, "note": "done"})
    assert node.status == NodeStatus.COMPLETED


def test_node_at_time():
    node = Node(kind=NodeKind.CODE_STATE, label="temporal")
    t_before = datetime.now(timezone.utc)
    time.sleep(0.01)

    v1 = node.evolve(data={"v": 1}, status=NodeStatus.PENDING)
    t_between = datetime.now(timezone.utc)
    time.sleep(0.01)

    v2 = node.evolve(data={"v": 2}, status=NodeStatus.ACTIVE)
    t_after = datetime.now(timezone.utc)

    # Before any versions
    assert node.at_time(t_before) is None

    # Between v1 and v2 should return v1
    result = node.at_time(t_between)
    assert result is not None
    assert result.version_id == v1.version_id

    # After v2 should return v2
    result = node.at_time(t_after)
    assert result is not None
    assert result.version_id == v2.version_id


def test_node_history_since():
    node = Node(kind=NodeKind.CODE_STATE, label="history")
    v1 = node.evolve(data={"v": 1}, status=NodeStatus.PENDING)
    time.sleep(0.01)
    t_cutoff = datetime.now(timezone.utc)
    time.sleep(0.01)
    v2 = node.evolve(data={"v": 2}, status=NodeStatus.ACTIVE)
    v3 = node.evolve(data={"v": 3}, status=NodeStatus.COMPLETED)

    result = node.history_since(t_cutoff)
    assert len(result) == 2
    assert result[0].version_id == v2.version_id
    assert result[1].version_id == v3.version_id


# ---------------------------------------------------------------
# Edge tests
# ---------------------------------------------------------------

def test_edge_creation():
    src = uuid4()
    tgt = uuid4()
    edge = Edge(source_id=src, target_id=tgt, kind=EdgeKind.CAUSAL)

    assert edge.source_id == src
    assert edge.target_id == tgt
    assert edge.kind == EdgeKind.CAUSAL
    assert edge.is_active is True
    assert edge.expired_at is None
    assert edge.weight.structural == 1.0
    assert edge.weight.confidence == 1.0


def test_edge_expire():
    edge = Edge(source_id=uuid4(), target_id=uuid4(), kind=EdgeKind.DEPENDENCY)
    assert edge.is_active is True

    edge.expire()
    assert edge.is_active is False
    assert edge.expired_at is not None


def test_edge_reweight():
    edge = Edge(source_id=uuid4(), target_id=uuid4(), kind=EdgeKind.SIMILARITY)
    assert edge.weight.structural == 1.0

    new_weight = EdgeWeight(structural=0.5, semantic=0.8, temporal=0.3, confidence=0.9)
    edge.reweight(new_weight)
    assert edge.weight.structural == 0.5
    assert edge.weight.semantic == 0.8
    assert edge.weight.temporal == 0.3
    assert edge.weight.confidence == 0.9


# ---------------------------------------------------------------
# Mutation tests
# ---------------------------------------------------------------

def test_mutation_inverse():
    m = Mutation(
        id=uuid4(),
        type=MutationType.ADD_NODE,
        timestamp=datetime.now(timezone.utc),
        target_id=uuid4(),
        before_state=None,
        after_state={"label": "test"},
        source="test",
    )
    inv = m.inverse()

    assert inv.type == MutationType.REMOVE_NODE
    assert inv.before_state == m.after_state
    assert inv.after_state == m.before_state
    assert inv.target_id == m.target_id
    assert inv.source == m.source


# ---------------------------------------------------------------
# Graph tests
# ---------------------------------------------------------------

def test_graph_add_node():
    g = TemporalGraph()
    assert g.node_count == 0

    n1 = g.add_node(NodeKind.CODE_STATE, "file_a.py", data={"content": "x"})
    assert g.node_count == 1

    n2 = g.add_node(NodeKind.TASK_STATE, "build", data={"cmd": "make"})
    assert g.node_count == 2
    assert g.get_node(n1.id) is n1
    assert g.get_node(n2.id) is n2


def test_graph_evolve_node():
    g = TemporalGraph()
    n = g.add_node(NodeKind.CODE_STATE, "file.py", data={"v": 1})
    assert len(n.versions) == 1

    g.evolve_node(n.id, data={"v": 2}, status=NodeStatus.ACTIVE)
    assert len(n.versions) == 2
    assert n.status == NodeStatus.ACTIVE


def test_graph_remove_node():
    g = TemporalGraph()
    n1 = g.add_node(NodeKind.CODE_STATE, "a.py", data={})
    n2 = g.add_node(NodeKind.CODE_STATE, "b.py", data={})
    edge = g.add_edge(n1.id, n2.id, EdgeKind.CAUSAL)

    g.remove_node(n1.id)
    assert n1.status == NodeStatus.SUPERSEDED
    assert edge.is_active is False


def test_graph_add_edge():
    g = TemporalGraph()
    n1 = g.add_node(NodeKind.CODE_STATE, "a.py", data={})
    n2 = g.add_node(NodeKind.CODE_STATE, "b.py", data={})

    edge = g.add_edge(n1.id, n2.id, EdgeKind.DEPENDENCY)
    assert g.edge_count == 1
    assert edge.source_id == n1.id
    assert edge.target_id == n2.id
    assert edge.kind == EdgeKind.DEPENDENCY


def test_graph_remove_edge():
    g = TemporalGraph()
    n1 = g.add_node(NodeKind.CODE_STATE, "a.py", data={})
    n2 = g.add_node(NodeKind.CODE_STATE, "b.py", data={})
    edge = g.add_edge(n1.id, n2.id, EdgeKind.CAUSAL)

    g.remove_edge(edge.id)
    assert edge.is_active is False
    assert edge.expired_at is not None


def test_graph_query_by_kind():
    g = TemporalGraph()
    g.add_node(NodeKind.CODE_STATE, "code1", data={})
    g.add_node(NodeKind.CODE_STATE, "code2", data={})
    g.add_node(NodeKind.TASK_STATE, "task1", data={})
    g.add_node(NodeKind.ERROR_STATE, "err1", data={})

    code_nodes = g.nodes_by_kind(NodeKind.CODE_STATE)
    assert len(code_nodes) == 2

    task_nodes = g.nodes_by_kind(NodeKind.TASK_STATE)
    assert len(task_nodes) == 1

    error_nodes = g.nodes_by_kind(NodeKind.ERROR_STATE)
    assert len(error_nodes) == 1


def test_graph_query_by_status():
    g = TemporalGraph()
    n1 = g.add_node(NodeKind.TASK_STATE, "t1", data={}, status=NodeStatus.PENDING)
    n2 = g.add_node(NodeKind.TASK_STATE, "t2", data={}, status=NodeStatus.ACTIVE)
    n3 = g.add_node(NodeKind.TASK_STATE, "t3", data={}, status=NodeStatus.COMPLETED)

    pending = g.nodes_by_status(NodeStatus.PENDING)
    assert len(pending) == 1
    assert pending[0].id == n1.id

    active = g.nodes_by_status(NodeStatus.ACTIVE)
    assert len(active) == 1
    assert active[0].id == n2.id


def test_graph_query_by_tag():
    g = TemporalGraph()
    g.add_node(NodeKind.CODE_STATE, "a", data={}, tags={"python", "backend"})
    g.add_node(NodeKind.CODE_STATE, "b", data={}, tags={"python", "frontend"})
    g.add_node(NodeKind.CODE_STATE, "c", data={}, tags={"rust", "backend"})

    python_nodes = g.nodes_by_tag("python")
    assert len(python_nodes) == 2

    backend_nodes = g.nodes_by_tag("backend")
    assert len(backend_nodes) == 2

    rust_nodes = g.nodes_by_tag("rust")
    assert len(rust_nodes) == 1


def test_graph_predecessors_successors():
    g = TemporalGraph()
    a = g.add_node(NodeKind.TASK_STATE, "a", data={})
    b = g.add_node(NodeKind.TASK_STATE, "b", data={})
    c = g.add_node(NodeKind.TASK_STATE, "c", data={})

    g.add_edge(a.id, b.id, EdgeKind.DEPENDENCY)
    g.add_edge(b.id, c.id, EdgeKind.DEPENDENCY)

    # b's predecessors should be [a]
    preds = g.predecessors(b.id)
    assert len(preds) == 1
    assert preds[0].id == a.id

    # b's successors should be [c]
    succs = g.successors(b.id)
    assert len(succs) == 1
    assert succs[0].id == c.id


def test_graph_topological_order():
    g = TemporalGraph()
    a = g.add_node(NodeKind.TASK_STATE, "a", data={})
    b = g.add_node(NodeKind.TASK_STATE, "b", data={})
    c = g.add_node(NodeKind.TASK_STATE, "c", data={})

    # a -> b -> c
    g.add_edge(a.id, b.id, EdgeKind.DEPENDENCY)
    g.add_edge(b.id, c.id, EdgeKind.DEPENDENCY)

    order = g.topological_order(EdgeKind.DEPENDENCY)
    ids = [n.id for n in order]
    assert ids.index(a.id) < ids.index(b.id)
    assert ids.index(b.id) < ids.index(c.id)


def test_graph_subgraph():
    g = TemporalGraph()
    n1 = g.add_node(NodeKind.CODE_STATE, "code", data={})
    n2 = g.add_node(NodeKind.TASK_STATE, "task", data={})
    n3 = g.add_node(NodeKind.CODE_STATE, "code2", data={})
    g.add_edge(n1.id, n3.id, EdgeKind.CAUSAL)
    g.add_edge(n1.id, n2.id, EdgeKind.CAUSAL)

    sub = g.subgraph(node_filter=lambda n: n.kind == NodeKind.CODE_STATE)
    assert sub.node_count == 2
    # Only the edge between code nodes should survive
    assert sub.edge_count == 1


def test_graph_diff():
    g1 = TemporalGraph()
    g1.add_node(NodeKind.CODE_STATE, "shared", data={"v": 1})
    g1.add_node(NodeKind.CODE_STATE, "only_in_g1", data={})

    g2 = TemporalGraph()
    g2.add_node(NodeKind.CODE_STATE, "shared", data={"v": 2}, status=NodeStatus.ACTIVE)
    g2.add_node(NodeKind.TASK_STATE, "only_in_g2", data={})

    diff = g1.diff(g2)
    # "only_in_g2" is added in g2
    assert len(diff.added_nodes) == 1
    # "only_in_g1" is removed from g1's perspective
    assert len(diff.removed_nodes) == 1
    # "shared" is modified (different status and data)
    assert len(diff.modified_nodes) == 1
    assert diff.edit_distance == 3


def test_graph_mutations_since():
    g = TemporalGraph()
    g.add_node(NodeKind.CODE_STATE, "first", data={})
    time.sleep(0.01)
    t_cutoff = datetime.now(timezone.utc)
    time.sleep(0.01)
    g.add_node(NodeKind.CODE_STATE, "second", data={})
    g.add_node(NodeKind.CODE_STATE, "third", data={})

    recent = g.mutations_since(t_cutoff)
    assert len(recent) == 2


def test_graph_edge_requires_existing_nodes():
    g = TemporalGraph()
    n1 = g.add_node(NodeKind.CODE_STATE, "exists", data={})
    fake_id = uuid4()

    try:
        g.add_edge(n1.id, fake_id, EdgeKind.CAUSAL)
        assert False, "Expected KeyError"
    except KeyError:
        pass

    try:
        g.add_edge(fake_id, n1.id, EdgeKind.CAUSAL)
        assert False, "Expected KeyError"
    except KeyError:
        pass
