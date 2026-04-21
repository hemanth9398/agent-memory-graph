from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import UUID, uuid4

from tagbrain.core.edge import EdgeKind, EdgeWeight
from tagbrain.core.graph import TemporalGraph, _node_state_snapshot, _edge_state_snapshot
from tagbrain.core.mutation import Mutation, MutationType
from tagbrain.core.node import Node, NodeKind, NodeStatus
from tagbrain.optimization.divergence import DivergenceEngine, DivergenceScore
from tagbrain.optimization.pathfinder import PathFinder
from tagbrain.optimization.scheduler import MutationScheduler
from tagbrain.targets.decomposer import DecompositionResult, TaskDecomposer, TaskSpec
from tagbrain.targets.evolving_target import EvolvingTarget
from tagbrain.targets.fixed_target import FixedTarget
from tagbrain.targets.target_graph import TargetMode
from tagbrain.temporal.snapshot import SnapshotManager, Snapshot, _serialize_graph
from tagbrain.temporal.timeline import Timeline


@dataclass
class BrainConfig:
    """Configuration for :class:`AgentBrain`."""

    max_history: int = 10000
    snapshot_interval: int = 100
    auto_prune: bool = True
    convergence_threshold: float = 0.01


class AgentBrain:
    """Main facade providing the primary public API for the TagBrain agent layer.

    Wraps the temporal knowledge graph, target management, mutation scheduling,
    timeline tracking, and snapshot management into a single cohesive interface.
    """

    def __init__(self, config: Optional[BrainConfig] = None) -> None:
        self.config = config if config is not None else BrainConfig()
        self.current_graph = TemporalGraph()
        self.target_mode: Optional[TargetMode] = None
        self.scheduler = MutationScheduler()
        self.timeline = Timeline()
        self.snapshots = SnapshotManager()
        self._decomposer = TaskDecomposer()
        self.session_metadata: dict[str, Any] = {}
        self._divergence_engine = DivergenceEngine()
        self._pathfinder = PathFinder()
        self._mutation_counter: int = 0

    # ------------------------------------------------------------------
    # Target Management
    # ------------------------------------------------------------------

    def set_target(self, task: TaskSpec, mode: str = "fixed") -> DecompositionResult:
        """Decompose a task specification and set it as the current target.

        Parameters
        ----------
        task:
            The high-level task to decompose into a target graph.
        mode:
            ``"fixed"`` for a frozen target or ``"evolving"`` for a mutable one.

        Returns
        -------
        DecompositionResult
            The result of decomposing the task, including the target graph
            and task-to-node mapping.
        """
        result = self._decomposer.decompose(task)
        if mode == "evolving":
            self.target_mode = EvolvingTarget(result.target_graph)
        else:
            self.target_mode = FixedTarget(result.target_graph)
        return result

    def set_target_graph(self, target: TemporalGraph, mode: str = "fixed") -> None:
        """Set a pre-built graph directly as the current target.

        Parameters
        ----------
        target:
            A pre-built :class:`TemporalGraph` to use as the target.
        mode:
            ``"fixed"`` for a frozen target or ``"evolving"`` for a mutable one.
        """
        if mode == "evolving":
            self.target_mode = EvolvingTarget(target)
        else:
            self.target_mode = FixedTarget(target)

    def get_divergence(self) -> DivergenceScore:
        """Compute the current divergence between the active graph and the target.

        Returns a :class:`DivergenceScore` with composite and per-component scores.
        If no target has been set, returns a zero-valued score.
        """
        if self.target_mode is None:
            return DivergenceScore()
        target_graph = self.target_mode.get_target()
        return self._divergence_engine.compute(
            self.current_graph,
            target_graph,
            mutation_count=self._mutation_counter,
        )

    def get_next_actions(self, n: int = 3) -> list[Mutation]:
        """Get suggested next mutations from the pathfinder.

        Parameters
        ----------
        n:
            Maximum number of mutation suggestions to return.

        Returns
        -------
        list[Mutation]
            Up to *n* suggested mutations that would reduce divergence from
            the target. Returns an empty list if no target is set.
        """
        if self.target_mode is None:
            return []
        target_graph = self.target_mode.get_target()
        suggestions = self._pathfinder.suggest_next(
            self.current_graph,
            target_graph,
            list(self.timeline._entries),
        )
        return suggestions[:n]

    # ------------------------------------------------------------------
    # State Recording
    # ------------------------------------------------------------------

    def record_code_change(
        self,
        file_path: str,
        change_type: str,
        description: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Node:
        """Add a CODE_STATE node representing a code change.

        Automatically creates CAUSAL edges to the most recent CODE_STATE nodes
        that share the same file path.

        Parameters
        ----------
        file_path:
            The path to the file that was changed.
        change_type:
            The type of change (e.g., ``"add"``, ``"modify"``, ``"delete"``).
        description:
            A human-readable description of the change.
        metadata:
            Optional extra metadata to attach.

        Returns
        -------
        Node
            The newly created CODE_STATE node.
        """
        data: dict[str, Any] = {
            "file_path": file_path,
            "change_type": change_type,
            "description": description,
        }
        if metadata:
            data["extra"] = metadata

        node = self.current_graph.add_node(
            kind=NodeKind.CODE_STATE,
            label=f"{change_type}: {file_path}",
            data=data,
            status=NodeStatus.ACTIVE,
            tags={"code", change_type, file_path},
        )

        # Link to related code nodes (same file path)
        for existing in self.current_graph.nodes_by_kind(NodeKind.CODE_STATE):
            if existing.id == node.id:
                continue
            current_version = existing.current
            if current_version and current_version.data.get("file_path") == file_path:
                self.current_graph.add_edge(
                    source_id=existing.id,
                    target_id=node.id,
                    kind=EdgeKind.CAUSAL,
                )

        self._record_to_timeline(node)
        self._maybe_snapshot()
        return node

    def record_task_progress(
        self,
        task_id: UUID,
        status: NodeStatus,
        details: Optional[dict[str, Any]] = None,
    ) -> Node:
        """Evolve an existing task node with a new status.

        Parameters
        ----------
        task_id:
            The UUID of the task node to update.
        status:
            The new status for the task.
        details:
            Optional additional data to merge into the node.

        Returns
        -------
        Node
            The evolved task node.

        Raises
        ------
        KeyError
            If *task_id* does not exist in the graph.
        """
        data: dict[str, Any] = details if details is not None else {}
        node = self.current_graph.evolve_node(
            node_id=task_id,
            data=data,
            status=status,
        )
        self._record_to_timeline(node)
        self._maybe_snapshot()
        return node

    def record_error(
        self,
        error_type: str,
        message: str,
        context: Optional[dict[str, Any]] = None,
    ) -> Node:
        """Add an ERROR_STATE node.

        Parameters
        ----------
        error_type:
            The category of error (e.g., ``"SyntaxError"``, ``"RuntimeError"``).
        message:
            The error message text.
        context:
            Optional context about where/how the error occurred.

        Returns
        -------
        Node
            The newly created ERROR_STATE node.
        """
        data: dict[str, Any] = {
            "error_type": error_type,
            "message": message,
        }
        if context:
            data["context"] = context

        node = self.current_graph.add_node(
            kind=NodeKind.ERROR_STATE,
            label=f"Error: {error_type}",
            data=data,
            status=NodeStatus.ACTIVE,
            tags={"error", error_type},
        )
        self._record_to_timeline(node)
        self._maybe_snapshot()
        return node

    def record_decision(
        self,
        decision: str,
        rationale: str,
        alternatives: Optional[list[str]] = None,
    ) -> Node:
        """Add an IDEA_STATE node representing a decision.

        Parameters
        ----------
        decision:
            Short description of the decision.
        rationale:
            The reasoning behind the decision.
        alternatives:
            Optional list of considered alternatives.

        Returns
        -------
        Node
            The newly created IDEA_STATE node.
        """
        data: dict[str, Any] = {
            "decision": decision,
            "rationale": rationale,
        }
        if alternatives:
            data["alternatives"] = alternatives

        node = self.current_graph.add_node(
            kind=NodeKind.IDEA_STATE,
            label=f"Decision: {decision}",
            data=data,
            status=NodeStatus.ACTIVE,
            tags={"decision"},
        )
        self._record_to_timeline(node)
        self._maybe_snapshot()
        return node

    def record_artifact(
        self,
        artifact_type: str,
        content: Any,
        related_to: Optional[list[UUID]] = None,
    ) -> Node:
        """Add an ARTIFACT node with optional CAUSAL edges to related nodes.

        Parameters
        ----------
        artifact_type:
            The type of artifact (e.g., ``"test_output"``, ``"log"``, ``"binary"``).
        content:
            The artifact content (stored in node data).
        related_to:
            Optional list of node UUIDs to connect via CAUSAL edges.

        Returns
        -------
        Node
            The newly created ARTIFACT node.
        """
        data: dict[str, Any] = {
            "artifact_type": artifact_type,
            "content": content,
        }

        node = self.current_graph.add_node(
            kind=NodeKind.ARTIFACT,
            label=f"Artifact: {artifact_type}",
            data=data,
            status=NodeStatus.ACTIVE,
            tags={"artifact", artifact_type},
        )

        if related_to:
            for related_id in related_to:
                if self.current_graph.get_node(related_id) is not None:
                    self.current_graph.add_edge(
                        source_id=related_id,
                        target_id=node.id,
                        kind=EdgeKind.CAUSAL,
                    )

        self._record_to_timeline(node)
        self._maybe_snapshot()
        return node

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def get_current_state(self) -> TemporalGraph:
        """Return the current temporal graph."""
        return self.current_graph

    def get_target_state(self) -> Optional[TemporalGraph]:
        """Return the current target graph, or ``None`` if no target is set."""
        if self.target_mode is None:
            return None
        return self.target_mode.get_target()

    def get_active_tasks(self) -> list[Node]:
        """Return all TASK_STATE nodes that are not COMPLETED or SUPERSEDED."""
        tasks = self.current_graph.nodes_by_kind(NodeKind.TASK_STATE)
        return [
            t for t in tasks
            if t.status not in (NodeStatus.COMPLETED, NodeStatus.SUPERSEDED)
        ]

    def get_blockers(self) -> list[Node]:
        """Return all nodes that have outgoing BLOCKS edges (i.e., are blocking others)."""
        blocker_ids: set[UUID] = set()
        for edge in self.current_graph.active_edges():
            if edge.kind == EdgeKind.BLOCKS:
                blocker_ids.add(edge.source_id)
        result: list[Node] = []
        for nid in blocker_ids:
            node = self.current_graph.get_node(nid)
            if node is not None:
                result.append(node)
        return result

    def get_history(self, since: Optional[datetime] = None) -> list[Mutation]:
        """Return the mutation history, optionally filtered by time.

        Parameters
        ----------
        since:
            If provided, only mutations after this timestamp are returned.
        """
        if since is not None:
            return [
                m for m in self.timeline._entries
                if m.timestamp > since
            ]
        return list(self.timeline._entries)

    def search_nodes(
        self,
        query: str,
        kind: Optional[NodeKind] = None,
        limit: int = 10,
    ) -> list[Node]:
        """Simple text search across node labels and data.

        Searches for the *query* string (case-insensitive) in node labels and
        serialized data values. Optionally filters by :class:`NodeKind`.

        Parameters
        ----------
        query:
            The search text.
        kind:
            Optional node kind filter.
        limit:
            Maximum number of results to return.

        Returns
        -------
        list[Node]
            Matching nodes, up to *limit*.
        """
        query_lower = query.lower()
        results: list[Node] = []

        candidates = (
            self.current_graph.nodes_by_kind(kind)
            if kind is not None
            else list(self.current_graph._nodes.values())
        )

        for node in candidates:
            if len(results) >= limit:
                break

            # Check label
            if query_lower in node.label.lower():
                results.append(node)
                continue

            # Check data values in current version
            current_version = node.current
            if current_version is not None:
                data_str = " ".join(
                    str(v) for v in current_version.data.values()
                ).lower()
                if query_lower in data_str:
                    results.append(node)

        return results

    # ------------------------------------------------------------------
    # Session Management
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Serialize the brain state to a JSON file.

        Saves the current graph, target graph (if any), session metadata,
        and timeline.
        """
        state: dict[str, Any] = {
            "config": {
                "max_history": self.config.max_history,
                "snapshot_interval": self.config.snapshot_interval,
                "auto_prune": self.config.auto_prune,
                "convergence_threshold": self.config.convergence_threshold,
            },
            "current_graph": _serialize_graph(self.current_graph),
            "target_mode": None,
            "session_metadata": self.session_metadata,
            "mutation_counter": self._mutation_counter,
            "timeline_entries": [
                _serialize_mutation(m) for m in self.timeline._entries
            ],
        }

        if self.target_mode is not None:
            target_graph = self.target_mode.get_target()
            state["target_mode"] = {
                "type": "evolving" if self.target_mode.is_mutable() else "fixed",
                "graph": _serialize_graph(target_graph),
            }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)

    @classmethod
    def load(cls, path: str) -> AgentBrain:
        """Load brain state from a JSON file.

        Restores the graph, target, session metadata, and timeline from a
        previously saved state.
        """
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)

        config_data = state.get("config", {})
        config = BrainConfig(
            max_history=config_data.get("max_history", 10000),
            snapshot_interval=config_data.get("snapshot_interval", 100),
            auto_prune=config_data.get("auto_prune", True),
            convergence_threshold=config_data.get("convergence_threshold", 0.01),
        )

        brain = cls(config=config)
        brain.session_metadata = state.get("session_metadata", {})
        brain._mutation_counter = state.get("mutation_counter", 0)

        # Restore current graph
        graph_data = state.get("current_graph", {})
        brain.current_graph = _deserialize_graph(graph_data)

        # Restore target
        target_data = state.get("target_mode")
        if target_data is not None:
            target_graph = _deserialize_graph(target_data.get("graph", {}))
            mode_type = target_data.get("type", "fixed")
            if mode_type == "evolving":
                brain.target_mode = EvolvingTarget(target_graph)
            else:
                brain.target_mode = FixedTarget(target_graph)

        # Restore timeline
        for entry_data in state.get("timeline_entries", []):
            mutation = _deserialize_mutation(entry_data)
            brain.timeline.append(mutation)

        return brain

    def checkpoint(self, label: str = "") -> UUID:
        """Create a snapshot of the current graph state.

        Parameters
        ----------
        label:
            Optional label for the snapshot.

        Returns
        -------
        UUID
            The unique identifier for the created snapshot.
        """
        snapshot = self.snapshots.capture(self.current_graph, label=label)
        return snapshot.id

    def rollback(self, checkpoint_id: UUID) -> None:
        """Restore the graph from a previously created snapshot.

        Parameters
        ----------
        checkpoint_id:
            The UUID of the snapshot to restore from.

        Raises
        ------
        KeyError
            If no snapshot with the given ID exists.
        """
        target_snapshot: Optional[Snapshot] = None
        for snap in self.snapshots._snapshots:
            if snap.id == checkpoint_id:
                target_snapshot = snap
                break

        if target_snapshot is None:
            raise KeyError(f"Snapshot {checkpoint_id} not found")

        self.current_graph = target_snapshot.restore()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _record_to_timeline(self, node: Node) -> None:
        """Append the latest graph mutation to the timeline and bump the counter."""
        if self.current_graph._mutation_log:
            latest = self.current_graph._mutation_log[-1]
            self.timeline.append(latest)
            self._mutation_counter += 1

            # Auto-prune timeline if it exceeds max_history
            if self.config.auto_prune and self.timeline.length > self.config.max_history:
                excess = self.timeline.length - self.config.max_history
                self.timeline._entries = self.timeline._entries[excess:]

    def _maybe_snapshot(self) -> None:
        """Create a snapshot if the mutation counter hits the snapshot interval."""
        if (
            self.config.snapshot_interval > 0
            and self._mutation_counter > 0
            and self._mutation_counter % self.config.snapshot_interval == 0
        ):
            self.snapshots.capture(
                self.current_graph,
                label=f"auto-{self._mutation_counter}",
            )


# ------------------------------------------------------------------
# Serialization helpers (module-level)
# ------------------------------------------------------------------

def _serialize_mutation(mutation: Mutation) -> dict[str, Any]:
    """Serialize a Mutation into a JSON-compatible dict."""
    return {
        "id": str(mutation.id),
        "type": mutation.type.value,
        "timestamp": mutation.timestamp.isoformat(),
        "target_id": str(mutation.target_id),
        "before_state": mutation.before_state,
        "after_state": mutation.after_state,
        "source": mutation.source,
        "metadata": mutation.metadata,
    }


def _deserialize_mutation(data: dict[str, Any]) -> Mutation:
    """Deserialize a dict back into a Mutation."""
    return Mutation(
        id=UUID(data["id"]),
        type=MutationType(data["type"]),
        timestamp=datetime.fromisoformat(data["timestamp"]),
        target_id=UUID(data["target_id"]),
        before_state=data.get("before_state"),
        after_state=data.get("after_state"),
        source=data.get("source", ""),
        metadata=data.get("metadata", {}),
    )


def _deserialize_graph(data: dict[str, Any]) -> TemporalGraph:
    """Reconstruct a TemporalGraph from serialized data.

    Uses the Snapshot.restore pattern: creates nodes first, remaps IDs,
    then adds edges referencing the original UUIDs.
    """
    graph = TemporalGraph(graph_id=data.get("graph_id", str(uuid4())))

    nodes_data: list[dict[str, Any]] = data.get("nodes", [])
    edges_data: list[dict[str, Any]] = data.get("edges", [])

    for node_info in nodes_data:
        kind = NodeKind(node_info.get("kind", "artifact"))
        label = node_info.get("label", "")
        node_data = node_info.get("data", {})
        status_val = node_info.get("status")
        status = NodeStatus(status_val) if status_val else NodeStatus.PENDING
        tags_raw = node_info.get("tags")
        tags = set(tags_raw) if tags_raw else None
        meta = node_info.get("metadata")

        node = graph.add_node(
            kind=kind,
            label=label,
            data=node_data,
            status=status,
            tags=tags,
            metadata=meta,
        )

        original_id_str = node_info.get("id")
        if original_id_str is not None:
            original_id = (
                UUID(original_id_str)
                if isinstance(original_id_str, str)
                else original_id_str
            )
            if original_id != node.id:
                del graph._nodes[node.id]
                del graph._adj[node.id]
                del graph._rev[node.id]
                node.id = original_id  # type: ignore[misc]
                graph._nodes[original_id] = node
                graph._adj[original_id] = set()
                graph._rev[original_id] = set()

    for edge_info in edges_data:
        source_id_raw = edge_info.get("source_id")
        target_id_raw = edge_info.get("target_id")
        source_id = (
            UUID(source_id_raw) if isinstance(source_id_raw, str) else source_id_raw
        )
        target_id = (
            UUID(target_id_raw) if isinstance(target_id_raw, str) else target_id_raw
        )
        kind = EdgeKind(edge_info.get("kind", "causal"))
        weight_raw = edge_info.get("weight")
        weight = EdgeWeight(**weight_raw) if weight_raw else None
        meta = edge_info.get("metadata")

        if source_id is not None and target_id is not None:
            graph.add_edge(
                source_id=source_id,
                target_id=target_id,
                kind=kind,
                weight=weight,
                metadata=meta,
            )

    return graph
