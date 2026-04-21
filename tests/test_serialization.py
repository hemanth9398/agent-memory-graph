"""Tests for tagbrain.serialization: codec, persistence."""

import sys
import tempfile
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tagbrain.core.node import Node, NodeKind, NodeStatus
from tagbrain.core.edge import Edge, EdgeKind, EdgeWeight
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.mutation import Mutation, MutationType
from tagbrain.serialization.codec import GraphCodec
from tagbrain.serialization.persistence import PersistenceManager


# ---------------------------------------------------------------
# Codec tests
# ---------------------------------------------------------------

def test_codec_encode_decode_node():
    codec = GraphCodec()

    node = Node(kind=NodeKind.CODE_STATE, label="test_file.py", tags={"python", "test"})
    node.evolve(data={"content": "print('hello')"}, status=NodeStatus.ACTIVE, metadata={"author": "dev"})
    node.evolve(data={"content": "print('world')"}, status=NodeStatus.COMPLETED)

    encoded = codec.encode_node(node)
    decoded = codec.decode_node(encoded)

    assert decoded.id == node.id
    assert decoded.kind == node.kind
    assert decoded.label == node.label
    assert decoded.tags == node.tags
    assert len(decoded.versions) == 2
    assert decoded.versions[0].status == NodeStatus.ACTIVE
    assert decoded.versions[1].status == NodeStatus.COMPLETED
    assert decoded.versions[0].data["content"] == "print('hello')"
    assert decoded.versions[1].data["content"] == "print('world')"


def test_codec_encode_decode_edge():
    codec = GraphCodec()

    src_id = uuid4()
    tgt_id = uuid4()
    edge = Edge(
        source_id=src_id,
        target_id=tgt_id,
        kind=EdgeKind.DEPENDENCY,
        weight=EdgeWeight(structural=0.8, semantic=0.6, temporal=0.4, confidence=0.9),
        metadata={"reason": "depends on"},
    )

    encoded = codec.encode_edge(edge)
    decoded = codec.decode_edge(encoded)

    assert decoded.id == edge.id
    assert decoded.source_id == src_id
    assert decoded.target_id == tgt_id
    assert decoded.kind == EdgeKind.DEPENDENCY
    assert decoded.weight.structural == 0.8
    assert decoded.weight.semantic == 0.6
    assert decoded.weight.temporal == 0.4
    assert decoded.weight.confidence == 0.9
    assert decoded.metadata["reason"] == "depends on"
    assert decoded.is_active is True


def test_codec_encode_decode_graph():
    codec = GraphCodec()

    g = TemporalGraph()
    n1 = g.add_node(NodeKind.CODE_STATE, "a.py", data={"lang": "python"}, tags={"code"})
    n2 = g.add_node(NodeKind.TASK_STATE, "build", data={"cmd": "make"}, status=NodeStatus.ACTIVE)
    e = g.add_edge(n1.id, n2.id, EdgeKind.CAUSAL)

    encoded = codec.encode_graph(g)
    decoded = codec.decode_graph(encoded)

    assert decoded.graph_id == g.graph_id
    assert decoded.node_count == 2
    assert decoded.edge_count == 1

    # Check that the node data survived
    decoded_node_labels = {n.label for n in decoded._nodes.values()}
    assert "a.py" in decoded_node_labels
    assert "build" in decoded_node_labels

    # Check that the edge survived
    decoded_edge = list(decoded._edges.values())[0]
    assert decoded_edge.kind == EdgeKind.CAUSAL


def test_codec_encode_decode_mutation():
    codec = GraphCodec()

    m = Mutation(
        id=uuid4(),
        type=MutationType.EVOLVE_NODE,
        timestamp=datetime.now(timezone.utc),
        target_id=uuid4(),
        before_state={"status": "pending"},
        after_state={"status": "active"},
        source="test_agent",
        metadata={"reason": "progress"},
    )

    encoded = codec.encode_mutation(m)
    decoded = codec.decode_mutation(encoded)

    assert decoded.id == m.id
    assert decoded.type == MutationType.EVOLVE_NODE
    assert decoded.target_id == m.target_id
    assert decoded.before_state == {"status": "pending"}
    assert decoded.after_state == {"status": "active"}
    assert decoded.source == "test_agent"
    assert decoded.metadata == {"reason": "progress"}


# ---------------------------------------------------------------
# Persistence tests
# ---------------------------------------------------------------

def test_persistence_save_load_graph():
    g = TemporalGraph()
    n1 = g.add_node(NodeKind.CODE_STATE, "file_a.py", data={"content": "hello"}, tags={"python"})
    n2 = g.add_node(NodeKind.TASK_STATE, "build", data={"cmd": "make"}, status=NodeStatus.ACTIVE)
    g.add_edge(n1.id, n2.id, EdgeKind.DEPENDENCY)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / "test_graph.json"
        pm = PersistenceManager()
        pm.save_graph(g, save_path)

        loaded = pm.load_graph(save_path)

        assert loaded.graph_id == g.graph_id
        assert loaded.node_count == 2
        assert loaded.edge_count == 1

        loaded_labels = {n.label for n in loaded._nodes.values()}
        assert "file_a.py" in loaded_labels
        assert "build" in loaded_labels

        loaded_edge = list(loaded._edges.values())[0]
        assert loaded_edge.kind == EdgeKind.DEPENDENCY
