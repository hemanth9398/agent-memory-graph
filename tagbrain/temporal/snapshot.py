from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import UUID, uuid4

from tagbrain.core.edge import EdgeKind, EdgeWeight
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.node import NodeKind, NodeStatus


@dataclass
class Snapshot:
    """An immutable capture of a :class:`TemporalGraph` at a specific point in time."""

    id: UUID
    graph_id: str
    timestamp: datetime
    label: str
    timeline_index: int
    serialized_state: dict[str, Any]

    def restore(self) -> TemporalGraph:
        """Reconstruct a :class:`TemporalGraph` from the serialized state.

        Creates a fresh graph and re-adds all nodes and edges stored in
        ``serialized_state``.
        """
        graph = TemporalGraph(graph_id=self.graph_id)

        nodes_data: list[dict[str, Any]] = self.serialized_state.get("nodes", [])
        edges_data: list[dict[str, Any]] = self.serialized_state.get("edges", [])

        # First pass: add all nodes
        for node_info in nodes_data:
            kind = NodeKind(node_info.get("kind", "artifact"))
            label = node_info.get("label", "")
            data = node_info.get("data", {})
            status_val = node_info.get("status")
            status = NodeStatus(status_val) if status_val else NodeStatus.PENDING
            tags_raw = node_info.get("tags")
            tags = set(tags_raw) if tags_raw else None
            meta = node_info.get("metadata")

            node = graph.add_node(
                kind=kind,
                label=label,
                data=data,
                status=status,
                tags=tags,
                metadata=meta,
            )

            # If the serialized state recorded a specific UUID, we need to
            # remap the internal node so later edge references work.  The
            # add_node call generates a new UUID, but the serialized edges
            # reference the *original* UUID.  We store a mapping to reconcile.
            original_id_str = node_info.get("id")
            if original_id_str is not None:
                original_id = UUID(original_id_str) if isinstance(original_id_str, str) else original_id_str
                if original_id != node.id:
                    # Re-register the node under its original UUID
                    del graph._nodes[node.id]
                    del graph._adj[node.id]
                    del graph._rev[node.id]
                    node.id = original_id  # type: ignore[misc]
                    graph._nodes[original_id] = node
                    graph._adj[original_id] = set()
                    graph._rev[original_id] = set()

        # Second pass: add all edges
        for edge_info in edges_data:
            source_id = UUID(edge_info["source_id"]) if isinstance(edge_info.get("source_id"), str) else edge_info.get("source_id")
            target_id = UUID(edge_info["target_id"]) if isinstance(edge_info.get("target_id"), str) else edge_info.get("target_id")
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


def _serialize_graph(graph: TemporalGraph) -> dict[str, Any]:
    """Serialize a graph's nodes and edges into a plain dict."""
    from tagbrain.core.graph import _node_state_snapshot, _edge_state_snapshot

    nodes: list[dict[str, Any]] = []
    for node in graph._nodes.values():
        nodes.append(_node_state_snapshot(node))

    edges: list[dict[str, Any]] = []
    for edge in graph._edges.values():
        edges.append(_edge_state_snapshot(edge))

    return {
        "graph_id": graph.graph_id,
        "nodes": nodes,
        "edges": edges,
    }


class SnapshotManager:
    """Manages creation, retrieval, and pruning of :class:`Snapshot` instances."""

    def __init__(self) -> None:
        self._snapshots: list[Snapshot] = []

    def capture(self, graph: TemporalGraph, label: str = "") -> Snapshot:
        """Capture the current state of *graph* as a new :class:`Snapshot`.

        The ``timeline_index`` is set to the graph's current mutation count so
        that snapshots can be correlated with timeline positions.
        """
        snapshot = Snapshot(
            id=uuid4(),
            graph_id=graph.graph_id,
            timestamp=datetime.now(timezone.utc),
            label=label,
            timeline_index=graph.mutation_count,
            serialized_state=_serialize_graph(graph),
        )
        self._snapshots.append(snapshot)
        return snapshot

    def get_by_label(self, label: str) -> Optional[Snapshot]:
        """Return the first snapshot matching *label*, or ``None``."""
        for snapshot in self._snapshots:
            if snapshot.label == label:
                return snapshot
        return None

    def get_nearest(self, timestamp: datetime) -> Optional[Snapshot]:
        """Return the snapshot whose timestamp is closest to *timestamp*.

        If there are no snapshots, returns ``None``.
        """
        if not self._snapshots:
            return None

        best: Optional[Snapshot] = None
        best_delta: Optional[float] = None

        for snapshot in self._snapshots:
            delta = abs((snapshot.timestamp - timestamp).total_seconds())
            if best_delta is None or delta < best_delta:
                best = snapshot
                best_delta = delta

        return best

    def prune(self, keep_count: int) -> int:
        """Remove older snapshots, keeping only the most recent *keep_count*.

        Returns the number of snapshots removed.
        """
        if keep_count < 0:
            keep_count = 0

        total = len(self._snapshots)
        if total <= keep_count:
            return 0

        removed = total - keep_count
        self._snapshots = self._snapshots[-keep_count:] if keep_count > 0 else []
        return removed
