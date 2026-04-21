"""Tests for tagbrain.agents: brain, working_memory, session."""

import sys
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tagbrain.agents.brain import AgentBrain, BrainConfig
from tagbrain.agents.working_memory import WorkingMemory
from tagbrain.agents.session import DevSession
from tagbrain.core.node import NodeKind, NodeStatus
from tagbrain.targets.decomposer import TaskSpec


# ---------------------------------------------------------------
# AgentBrain tests
# ---------------------------------------------------------------

def test_brain_create():
    brain = AgentBrain()
    assert brain.current_graph is not None
    assert brain.current_graph.node_count == 0
    assert brain.target_mode is None
    assert brain.timeline.length == 0


def test_brain_set_target():
    brain = AgentBrain()
    spec = TaskSpec(
        description="Build feature X",
        subtasks=["design API", "implement API", "write tests"],
    )
    result = brain.set_target(spec, mode="fixed")

    assert brain.target_mode is not None
    assert brain.target_mode.is_mutable() is False
    assert result.target_graph.node_count > 0
    assert "Build feature X" in result.task_node_mapping


def test_brain_record_code_change():
    brain = AgentBrain()
    node = brain.record_code_change(
        file_path="src/main.py",
        change_type="modify",
        description="Added new function",
    )

    assert node is not None
    assert node.kind == NodeKind.CODE_STATE
    assert node.status == NodeStatus.ACTIVE
    assert brain.current_graph.node_count == 1
    assert brain.timeline.length >= 1


def test_brain_record_error():
    brain = AgentBrain()
    node = brain.record_error(
        error_type="SyntaxError",
        message="unexpected EOF",
        context={"file": "test.py", "line": 42},
    )

    assert node is not None
    assert node.kind == NodeKind.ERROR_STATE
    assert node.status == NodeStatus.ACTIVE
    assert brain.current_graph.node_count == 1


def test_brain_record_decision():
    brain = AgentBrain()
    node = brain.record_decision(
        decision="Use PostgreSQL",
        rationale="Better for relational data",
        alternatives=["MongoDB", "SQLite"],
    )

    assert node is not None
    assert node.kind == NodeKind.IDEA_STATE
    assert "Use PostgreSQL" in node.label


def test_brain_get_divergence():
    brain = AgentBrain()
    spec = TaskSpec(
        description="Build feature",
        subtasks=["step A", "step B"],
    )
    brain.set_target(spec)

    score = brain.get_divergence()
    assert score is not None
    assert score.composite >= 0.0
    assert score.composite <= 1.0


def test_brain_search_nodes():
    brain = AgentBrain()
    brain.record_code_change("auth.py", "add", "Add authentication module")
    brain.record_code_change("db.py", "add", "Add database connector")
    brain.record_error("ImportError", "Cannot import auth module")

    results = brain.search_nodes("auth")
    assert len(results) >= 1
    # At least one result should contain "auth" in label or data
    found_auth = any("auth" in n.label.lower() for n in results)
    assert found_auth, "Expected at least one node with 'auth' in label"


def test_brain_checkpoint_rollback():
    brain = AgentBrain()
    brain.record_code_change("a.py", "add", "Initial file")
    initial_count = brain.current_graph.node_count

    cp_id = brain.checkpoint(label="before-changes")

    brain.record_code_change("b.py", "add", "Second file")
    brain.record_code_change("c.py", "add", "Third file")
    assert brain.current_graph.node_count > initial_count

    brain.rollback(cp_id)
    # After rollback, we should have the state at the checkpoint
    # The restored graph comes from snapshot which re-creates nodes
    assert brain.current_graph.node_count == initial_count


# ---------------------------------------------------------------
# WorkingMemory tests
# ---------------------------------------------------------------

def test_working_memory_recall():
    brain = AgentBrain()
    brain.record_code_change("auth.py", "add", "Authentication module")
    brain.record_code_change("db.py", "add", "Database layer")
    brain.record_error("ConnectionError", "Database connection failed")

    wm = WorkingMemory(brain)
    wm.push_context("debugging database issues")

    results = wm.recall("database")
    assert len(results) >= 1
    # At least one result should relate to database
    summaries = [e.summary.lower() for e in results]
    found_db = any("db" in s or "database" in s for s in summaries)
    assert found_db, f"Expected database-related result, got summaries: {summaries}"


def test_working_memory_decay():
    brain = AgentBrain()
    node = brain.record_code_change("test.py", "add", "Test file")

    wm = WorkingMemory(brain)
    wm.attend(node.id, weight=1.0)
    assert wm._attention_weights[node.id] == 1.0

    wm.decay()
    assert wm._attention_weights[node.id] < 1.0
    assert wm._attention_weights[node.id] > 0.0

    # After many decays, weight should drop below threshold and be removed
    for _ in range(500):
        wm.decay()
    assert node.id not in wm._attention_weights


# ---------------------------------------------------------------
# DevSession tests
# ---------------------------------------------------------------

def test_session_events():
    brain = AgentBrain()
    session = DevSession(brain=brain)

    session.on_file_change("main.py", "modify", description="Fix bug")
    session.on_error("RuntimeError", "Division by zero")
    session.on_command("python test.py", output="OK", exit_code=0)
    session.on_decision("Refactor auth", rationale="Too complex")

    assert session.event_count == 4

    # Query by type
    file_events = [e for e in session._events if e.event_type == "file_change"]
    assert len(file_events) == 1

    error_events = [e for e in session._events if e.event_type == "error"]
    assert len(error_events) == 1

    command_events = [e for e in session._events if e.event_type == "command"]
    assert len(command_events) == 1

    decision_events = [e for e in session._events if e.event_type == "decision"]
    assert len(decision_events) == 1
