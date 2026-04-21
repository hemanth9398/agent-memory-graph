"""Tests for tagbrain.temporal: clock, timeline, snapshot."""

import sys
import time
from pathlib import Path
from datetime import datetime, timezone, timedelta
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tagbrain.temporal.clock import HybridTimestamp, TemporalClock
from tagbrain.temporal.timeline import Timeline
from tagbrain.temporal.snapshot import Snapshot, SnapshotManager, _serialize_graph
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.node import NodeKind, NodeStatus
from tagbrain.core.edge import EdgeKind
from tagbrain.core.mutation import Mutation, MutationType


# ---------------------------------------------------------------
# HybridTimestamp tests
# ---------------------------------------------------------------

def test_hybrid_timestamp_ordering():
    t1 = HybridTimestamp(wall_time=datetime(2025, 1, 1, tzinfo=timezone.utc), logical=0)
    t2 = HybridTimestamp(wall_time=datetime(2025, 1, 1, tzinfo=timezone.utc), logical=1)
    t3 = HybridTimestamp(wall_time=datetime(2025, 1, 2, tzinfo=timezone.utc), logical=0)

    assert t1 < t2
    assert t2 < t3
    assert t1 < t3
    assert not (t2 < t1)
    assert t1 <= t1
    assert t1 == HybridTimestamp(wall_time=datetime(2025, 1, 1, tzinfo=timezone.utc), logical=0)


# ---------------------------------------------------------------
# TemporalClock tests
# ---------------------------------------------------------------

def test_temporal_clock_monotonic():
    clock = TemporalClock()
    timestamps = [clock.now() for _ in range(100)]
    for i in range(1, len(timestamps)):
        assert timestamps[i] > timestamps[i - 1], (
            f"Timestamp {i} ({timestamps[i]}) is not greater than "
            f"timestamp {i-1} ({timestamps[i-1]})"
        )


def test_temporal_clock_advance():
    clock = TemporalClock()
    ts1 = clock.now()

    # Create an observed timestamp far in the future
    future_wall = ts1.wall_time + timedelta(hours=1)
    observed = HybridTimestamp(wall_time=future_wall, logical=5)

    advanced = clock.advance_to(observed)
    assert advanced > observed, (
        f"Advanced timestamp {advanced} should be > observed {observed}"
    )

    # Next call to now() should also be after the advanced timestamp
    ts_after = clock.now()
    assert ts_after > advanced


# ---------------------------------------------------------------
# Timeline tests
# ---------------------------------------------------------------

def _make_mutation(source="test", timestamp=None):
    return Mutation(
        id=uuid4(),
        type=MutationType.ADD_NODE,
        timestamp=timestamp or datetime.now(timezone.utc),
        target_id=uuid4(),
        before_state=None,
        after_state={"label": "x"},
        source=source,
    )


def test_timeline_append_and_length():
    tl = Timeline()
    assert tl.length == 0

    idx0 = tl.append(_make_mutation())
    assert idx0 == 0
    assert tl.length == 1

    idx1 = tl.append(_make_mutation())
    assert idx1 == 1
    assert tl.length == 2


def test_timeline_entries_between():
    tl = Timeline()
    t_start = datetime.now(timezone.utc)
    time.sleep(0.01)

    m1 = _make_mutation()
    tl.append(m1)
    time.sleep(0.01)

    m2 = _make_mutation()
    tl.append(m2)
    time.sleep(0.01)
    t_end = datetime.now(timezone.utc)

    # Both mutations should be in [t_start, t_end]
    result = tl.entries_between(t_start, t_end)
    assert len(result) == 2

    # Narrow window should filter
    result_narrow = tl.entries_between(m1.timestamp, m1.timestamp)
    assert len(result_narrow) == 1
    assert result_narrow[0].id == m1.id


def test_timeline_entries_by_source():
    tl = Timeline()
    tl.append(_make_mutation(source="agent_a"))
    tl.append(_make_mutation(source="agent_b"))
    tl.append(_make_mutation(source="agent_a"))

    a_entries = tl.entries_by_source("agent_a")
    assert len(a_entries) == 2

    b_entries = tl.entries_by_source("agent_b")
    assert len(b_entries) == 1

    c_entries = tl.entries_by_source("agent_c")
    assert len(c_entries) == 0


def test_timeline_branch():
    tl = Timeline()
    for i in range(5):
        tl.append(_make_mutation())

    branch = tl.branch("test-branch", at_index=3)
    assert branch.length == 3

    full_branch = tl.branch("full-branch")
    assert full_branch.length == 5


def test_timeline_rollback():
    tl = Timeline()
    g = TemporalGraph()

    for i in range(4):
        tl.append(_make_mutation())

    # Rollback from index 2 onward (entries 2 and 3)
    inverse_mutations = tl.rollback_to(g, index=2)
    assert len(inverse_mutations) == 2
    # They should be in reverse order
    assert inverse_mutations[0].type == MutationType.REMOVE_NODE  # inverse of ADD_NODE
    assert inverse_mutations[1].type == MutationType.REMOVE_NODE


# ---------------------------------------------------------------
# Snapshot tests
# ---------------------------------------------------------------

def test_snapshot_capture_and_restore():
    g = TemporalGraph()
    n1 = g.add_node(NodeKind.CODE_STATE, "file_a.py", data={"content": "hello"}, tags={"python"})
    n2 = g.add_node(NodeKind.TASK_STATE, "build", data={"cmd": "make"})
    g.add_edge(n1.id, n2.id, EdgeKind.CAUSAL)

    mgr = SnapshotManager()
    snap = mgr.capture(g, label="checkpoint-1")

    assert snap.label == "checkpoint-1"
    assert snap.graph_id == g.graph_id

    # Restore and verify
    restored = snap.restore()
    assert restored.node_count == 2
    assert restored.edge_count == 1

    # Check that the nodes have the expected labels
    restored_labels = {n.label for n in restored._nodes.values()}
    assert "file_a.py" in restored_labels
    assert "build" in restored_labels


def test_snapshot_manager_prune():
    g = TemporalGraph()
    g.add_node(NodeKind.CODE_STATE, "test", data={})

    mgr = SnapshotManager()
    for i in range(10):
        mgr.capture(g, label=f"snap-{i}")

    assert len(mgr._snapshots) == 10

    removed = mgr.prune(keep_count=3)
    assert removed == 7
    assert len(mgr._snapshots) == 3
    # The kept snapshots should be the most recent ones
    assert mgr._snapshots[0].label == "snap-7"
    assert mgr._snapshots[1].label == "snap-8"
    assert mgr._snapshots[2].label == "snap-9"
