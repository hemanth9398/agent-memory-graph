from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional
from uuid import UUID, uuid4

from tagbrain.core.edge import Edge, EdgeKind, EdgeWeight
from tagbrain.core.mutation import (
    GraphDiff,
    Mutation,
    MutationBatch,
    MutationType,
)
from tagbrain.core.node import Node, NodeKind, NodeStatus


def _node_state_snapshot(node: Node) -> dict[str, Any]:
    """Capture the current state of a node as a plain dict for mutation records."""
    current = node.current
    return {
        "id": str(node.id),
        "kind": node.kind.value,
        "label": node.label,
        "status": current.status.value if current else None,
        "data": dict(current.data) if current else {},
        "metadata": dict(current.metadata) if current else {},
        "version_id": str(current.version_id) if current else None,
        "tags": sorted(node.tags),
    }


def _edge_state_snapshot(edge: Edge) -> dict[str, Any]:
    """Capture the current state of an edge as a plain dict for mutation records."""
    return {
        "id": str(edge.id),
        "source_id": str(edge.source_id),
        "target_id": str(edge.target_id),
        "kind": edge.kind.value,
        "weight": {
            "structural": edge.weight.structural,
            "semantic": edge.weight.semantic,
            "temporal": edge.weight.temporal,
            "confidence": edge.weight.confidence,
        },
        "expired_at": edge.expired_at.isoformat() if edge.expired_at else None,
        "metadata": dict(edge.metadata),
    }


def _record_mutation(
    mutation_type: MutationType,
    target_id: UUID,
    before_state: Optional[dict] = None,
    after_state: Optional[dict] = None,
    source: str = "",
    metadata: Optional[dict] = None,
) -> Mutation:
    """Create an immutable Mutation record."""
    return Mutation(
        id=uuid4(),
        type=mutation_type,
        timestamp=datetime.now(timezone.utc),
        target_id=target_id,
        before_state=before_state,
        after_state=after_state,
        source=source,
        metadata=metadata if metadata is not None else {},
    )


@dataclass
class TemporalGraph:
    """Central temporal knowledge graph using pure-Python adjacency lists.

    Every structural change is recorded as an immutable :class:`Mutation` so
    the full history of the graph can be replayed, diffed, or rolled back.
    """

    graph_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    # Adjacency: node_id -> set of (target_id, edge_id)
    _adj: dict[UUID, set[tuple[UUID, UUID]]] = field(default_factory=dict, repr=False)
    # Reverse adjacency: node_id -> set of (source_id, edge_id)
    _rev: dict[UUID, set[tuple[UUID, UUID]]] = field(default_factory=dict, repr=False)
    _nodes: dict[UUID, Node] = field(default_factory=dict, repr=False)
    _edges: dict[UUID, Edge] = field(default_factory=dict, repr=False)
    _mutation_log: list[Mutation] = field(default_factory=list, repr=False)

    # ------------------------------------------------------------------
    # Node operations
    # ------------------------------------------------------------------

    def add_node(
        self,
        kind: NodeKind,
        label: str,
        data: dict[str, Any],
        status: NodeStatus = NodeStatus.PENDING,
        tags: Optional[set[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Node:
        """Create a node with an initial version, add it to the graph, and record a mutation."""
        node = Node(
            kind=kind,
            label=label,
            tags=tags if tags is not None else set(),
        )
        node.evolve(data=data, status=status, metadata=metadata)

        self._nodes[node.id] = node
        self._adj[node.id] = set()
        self._rev[node.id] = set()

        after = _node_state_snapshot(node)
        mutation = _record_mutation(
            MutationType.ADD_NODE,
            target_id=node.id,
            before_state=None,
            after_state=after,
        )
        self._mutation_log.append(mutation)

        return node

    def get_node(self, node_id: UUID) -> Optional[Node]:
        """Return the node with *node_id*, or ``None`` if it does not exist."""
        return self._nodes.get(node_id)

    def evolve_node(
        self,
        node_id: UUID,
        data: dict[str, Any],
        status: Optional[NodeStatus] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Node:
        """Evolve a node to a new version and record an EVOLVE_NODE mutation.

        Raises :class:`KeyError` if *node_id* is not present in the graph.
        """
        node = self._nodes.get(node_id)
        if node is None:
            raise KeyError(f"Node {node_id} not found in graph")

        before = _node_state_snapshot(node)
        node.evolve(data=data, status=status, metadata=metadata)
        after = _node_state_snapshot(node)

        mutation = _record_mutation(
            MutationType.EVOLVE_NODE,
            target_id=node_id,
            before_state=before,
            after_state=after,
        )
        self._mutation_log.append(mutation)

        return node

    def remove_node(self, node_id: UUID) -> Mutation:
        """Soft-remove a node by superseding it and expiring all connected edges.

        Returns the recorded ``REMOVE_NODE`` mutation.
        Raises :class:`KeyError` if *node_id* is not present in the graph.
        """
        node = self._nodes.get(node_id)
        if node is None:
            raise KeyError(f"Node {node_id} not found in graph")

        before = _node_state_snapshot(node)

        # Supersede the node
        current = node.current
        node.evolve(
            data=dict(current.data) if current else {},
            status=NodeStatus.SUPERSEDED,
            metadata=dict(current.metadata) if current else {},
        )

        # Soft-expire all connected edges
        connected_edge_ids: list[UUID] = []
        for edge in list(self._edges.values()):
            if edge.source_id == node_id or edge.target_id == node_id:
                if edge.is_active:
                    edge.expire()
                    connected_edge_ids.append(edge.id)

        # Remove from adjacency structures
        if node_id in self._adj:
            for target_id, edge_id in list(self._adj[node_id]):
                self._rev[target_id].discard((node_id, edge_id))
            del self._adj[node_id]
        if node_id in self._rev:
            for source_id, edge_id in list(self._rev[node_id]):
                self._adj[source_id].discard((node_id, edge_id))
            del self._rev[node_id]

        after = _node_state_snapshot(node)
        mutation = _record_mutation(
            MutationType.REMOVE_NODE,
            target_id=node_id,
            before_state=before,
            after_state=after,
            metadata={"expired_edges": [str(eid) for eid in connected_edge_ids]},
        )
        self._mutation_log.append(mutation)

        return mutation

    # ------------------------------------------------------------------
    # Edge operations
    # ------------------------------------------------------------------

    def add_edge(
        self,
        source_id: UUID,
        target_id: UUID,
        kind: EdgeKind,
        weight: Optional[EdgeWeight] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Edge:
        """Create a directed edge between two existing nodes.

        Raises :class:`KeyError` if either endpoint does not exist.
        """
        if source_id not in self._nodes:
            raise KeyError(f"Source node {source_id} not found in graph")
        if target_id not in self._nodes:
            raise KeyError(f"Target node {target_id} not found in graph")

        edge = Edge(
            source_id=source_id,
            target_id=target_id,
            kind=kind,
            weight=weight if weight is not None else EdgeWeight(),
            metadata=metadata if metadata is not None else {},
        )

        self._edges[edge.id] = edge
        self._adj.setdefault(source_id, set()).add((target_id, edge.id))
        self._rev.setdefault(target_id, set()).add((source_id, edge.id))

        after = _edge_state_snapshot(edge)
        mutation = _record_mutation(
            MutationType.ADD_EDGE,
            target_id=edge.id,
            before_state=None,
            after_state=after,
        )
        self._mutation_log.append(mutation)

        return edge

    def get_edge(self, edge_id: UUID) -> Optional[Edge]:
        """Return the edge with *edge_id*, or ``None`` if it does not exist."""
        return self._edges.get(edge_id)

    def remove_edge(self, edge_id: UUID) -> Mutation:
        """Soft-expire an edge and remove it from the adjacency structures.

        Returns the recorded ``REMOVE_EDGE`` mutation.
        Raises :class:`KeyError` if *edge_id* is not found.
        """
        edge = self._edges.get(edge_id)
        if edge is None:
            raise KeyError(f"Edge {edge_id} not found in graph")

        before = _edge_state_snapshot(edge)
        edge.expire()

        # Remove from adjacency
        if edge.source_id in self._adj:
            self._adj[edge.source_id].discard((edge.target_id, edge.id))
        if edge.target_id in self._rev:
            self._rev[edge.target_id].discard((edge.source_id, edge.id))

        after = _edge_state_snapshot(edge)
        mutation = _record_mutation(
            MutationType.REMOVE_EDGE,
            target_id=edge_id,
            before_state=before,
            after_state=after,
        )
        self._mutation_log.append(mutation)

        return mutation

    # ------------------------------------------------------------------
    # Query operations
    # ------------------------------------------------------------------

    def nodes_by_kind(self, kind: NodeKind) -> list[Node]:
        """Return all nodes matching the given :class:`NodeKind`."""
        return [n for n in self._nodes.values() if n.kind == kind]

    def nodes_by_status(self, status: NodeStatus) -> list[Node]:
        """Return all nodes whose current version has the given status."""
        return [n for n in self._nodes.values() if n.status == status]

    def nodes_by_tag(self, tag: str) -> list[Node]:
        """Return all nodes that contain *tag* in their tag set."""
        return [n for n in self._nodes.values() if tag in n.tags]

    def predecessors(self, node_id: UUID, edge_kind: Optional[EdgeKind] = None) -> list[Node]:
        """Return nodes with active edges pointing TO *node_id*."""
        result: list[Node] = []
        for edge in self._edges.values():
            if not edge.is_active:
                continue
            if edge.target_id != node_id:
                continue
            if edge_kind is not None and edge.kind != edge_kind:
                continue
            source_node = self._nodes.get(edge.source_id)
            if source_node is not None and source_node not in result:
                result.append(source_node)
        return result

    def successors(self, node_id: UUID, edge_kind: Optional[EdgeKind] = None) -> list[Node]:
        """Return nodes that *node_id* points TO via active edges."""
        result: list[Node] = []
        for edge in self._edges.values():
            if not edge.is_active:
                continue
            if edge.source_id != node_id:
                continue
            if edge_kind is not None and edge.kind != edge_kind:
                continue
            target_node = self._nodes.get(edge.target_id)
            if target_node is not None and target_node not in result:
                result.append(target_node)
        return result

    def subgraph(
        self,
        node_filter: Optional[Callable[[Node], bool]] = None,
        edge_filter: Optional[Callable[[Edge], bool]] = None,
    ) -> TemporalGraph:
        """Extract a filtered subgraph as a new :class:`TemporalGraph`."""
        sub = TemporalGraph()

        accepted_node_ids: set[UUID] = set()
        for node in self._nodes.values():
            if node_filter is None or node_filter(node):
                accepted_node_ids.add(node.id)
                sub._nodes[node.id] = node
                sub._adj[node.id] = set()
                sub._rev[node.id] = set()

        for edge in self._edges.values():
            if edge.source_id not in accepted_node_ids:
                continue
            if edge.target_id not in accepted_node_ids:
                continue
            if edge_filter is not None and not edge_filter(edge):
                continue
            sub._edges[edge.id] = edge
            if edge.is_active:
                sub._adj[edge.source_id].add((edge.target_id, edge.id))
                sub._rev[edge.target_id].add((edge.source_id, edge.id))

        return sub

    def topological_order(self, edge_kind: EdgeKind = EdgeKind.DEPENDENCY) -> list[Node]:
        """Return nodes in topological order over active edges of the given kind.

        Uses Kahn's algorithm. Raises ValueError if a cycle is detected.
        """
        # Build a temporary adjacency and in-degree map for the relevant edges
        adj: dict[UUID, list[UUID]] = {}
        in_degree: dict[UUID, int] = {}
        involved: set[UUID] = set()

        for edge in self._edges.values():
            if not edge.is_active or edge.kind != edge_kind:
                continue
            involved.add(edge.source_id)
            involved.add(edge.target_id)
            adj.setdefault(edge.source_id, []).append(edge.target_id)
            in_degree.setdefault(edge.source_id, 0)
            in_degree[edge.target_id] = in_degree.get(edge.target_id, 0) + 1

        # Kahn's algorithm
        queue = deque(nid for nid in involved if in_degree.get(nid, 0) == 0)
        ordered: list[UUID] = []

        while queue:
            nid = queue.popleft()
            ordered.append(nid)
            for neighbor in adj.get(nid, []):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(ordered) != len(involved):
            raise ValueError("Cycle detected in graph for edge kind: " + edge_kind.value)

        return [self._nodes[nid] for nid in ordered if nid in self._nodes]

    def active_nodes(self) -> list[Node]:
        """Return all nodes whose current status is not SUPERSEDED."""
        return [n for n in self._nodes.values() if n.status != NodeStatus.SUPERSEDED]

    def active_edges(self) -> list[Edge]:
        """Return all edges that have not been expired."""
        return [e for e in self._edges.values() if e.is_active]

    # ------------------------------------------------------------------
    # Temporal
    # ------------------------------------------------------------------

    def mutations_since(self, timestamp: datetime) -> list[Mutation]:
        """Return all mutations whose timestamp is strictly after *timestamp*."""
        if not self._mutation_log:
            return []
        timestamps = [m.timestamp for m in self._mutation_log]
        idx = bisect.bisect_right(timestamps, timestamp)
        return self._mutation_log[idx:]

    # ------------------------------------------------------------------
    # Diff
    # ------------------------------------------------------------------

    def diff(self, other: TemporalGraph) -> GraphDiff:
        """Compare this graph to *other* and return a :class:`GraphDiff`.

        Nodes matched by ``(label, kind)``. Edges matched by ``(source_id, target_id, kind)``.
        """
        gd = GraphDiff()

        self_node_key: dict[tuple[str, NodeKind], Node] = {
            (n.label, n.kind): n for n in self._nodes.values()
        }
        other_node_key: dict[tuple[str, NodeKind], Node] = {
            (n.label, n.kind): n for n in other._nodes.values()
        }

        self_keys = set(self_node_key.keys())
        other_keys = set(other_node_key.keys())

        for key in other_keys - self_keys:
            gd.added_nodes.append(other_node_key[key].id)

        for key in self_keys - other_keys:
            gd.removed_nodes.append(self_node_key[key].id)

        for key in self_keys & other_keys:
            sn = self_node_key[key]
            on = other_node_key[key]
            s_snap = _node_state_snapshot(sn)
            o_snap = _node_state_snapshot(on)
            if s_snap["status"] != o_snap["status"] or s_snap["data"] != o_snap["data"]:
                gd.modified_nodes.append((sn.id, s_snap, o_snap))

        self_edge_key: dict[tuple[UUID, UUID, EdgeKind], Edge] = {
            (e.source_id, e.target_id, e.kind): e for e in self._edges.values()
        }
        other_edge_key: dict[tuple[UUID, UUID, EdgeKind], Edge] = {
            (e.source_id, e.target_id, e.kind): e for e in other._edges.values()
        }

        self_ekeys = set(self_edge_key.keys())
        other_ekeys = set(other_edge_key.keys())

        for key in other_ekeys - self_ekeys:
            gd.added_edges.append(other_edge_key[key].id)

        for key in self_ekeys - other_ekeys:
            gd.removed_edges.append(self_edge_key[key].id)

        for key in self_ekeys & other_ekeys:
            se = self_edge_key[key]
            oe = other_edge_key[key]
            s_esnap = _edge_state_snapshot(se)
            o_esnap = _edge_state_snapshot(oe)
            if s_esnap["weight"] != o_esnap["weight"] or s_esnap["expired_at"] != o_esnap["expired_at"]:
                gd.modified_edges.append((se.id, s_esnap, o_esnap))

        return gd

    # ------------------------------------------------------------------
    # Batch
    # ------------------------------------------------------------------

    def apply_batch(self, batch: MutationBatch) -> list[Mutation]:
        """Apply every mutation in *batch* and return the recorded mutations."""
        recorded: list[Mutation] = []

        for m in batch.mutations:
            if m.type == MutationType.ADD_NODE:
                after = m.after_state or {}
                kind = NodeKind(after.get("kind", "artifact"))
                label = after.get("label", "")
                data = after.get("data", {})
                status_val = after.get("status")
                status = NodeStatus(status_val) if status_val else NodeStatus.PENDING
                tags_raw = after.get("tags")
                tags = set(tags_raw) if tags_raw else None
                meta = after.get("metadata")
                self.add_node(kind=kind, label=label, data=data, status=status, tags=tags, metadata=meta)
                recorded.append(self._mutation_log[-1])

            elif m.type == MutationType.EVOLVE_NODE:
                after = m.after_state or {}
                data = after.get("data", {})
                status_val = after.get("status")
                status = NodeStatus(status_val) if status_val else None
                meta = after.get("metadata")
                self.evolve_node(node_id=m.target_id, data=data, status=status, metadata=meta)
                recorded.append(self._mutation_log[-1])

            elif m.type == MutationType.REMOVE_NODE:
                mutation = self.remove_node(m.target_id)
                recorded.append(mutation)

            elif m.type == MutationType.ADD_EDGE:
                after = m.after_state or {}
                source_id = UUID(after["source_id"]) if isinstance(after.get("source_id"), str) else after.get("source_id", m.target_id)
                target_id = UUID(after["target_id"]) if isinstance(after.get("target_id"), str) else after.get("target_id", m.target_id)
                kind = EdgeKind(after.get("kind", "causal"))
                weight_raw = after.get("weight")
                weight = EdgeWeight(**weight_raw) if weight_raw else None
                meta = after.get("metadata")
                self.add_edge(source_id=source_id, target_id=target_id, kind=kind, weight=weight, metadata=meta)
                recorded.append(self._mutation_log[-1])

            elif m.type == MutationType.REWEIGHT_EDGE:
                edge = self._edges.get(m.target_id)
                if edge is None:
                    raise KeyError(f"Edge {m.target_id} not found in graph")
                after = m.after_state or {}
                weight_raw = after.get("weight", {})
                before_snap = _edge_state_snapshot(edge)
                edge.reweight(EdgeWeight(**weight_raw))
                after_snap = _edge_state_snapshot(edge)
                mutation = _record_mutation(
                    MutationType.REWEIGHT_EDGE,
                    target_id=m.target_id,
                    before_state=before_snap,
                    after_state=after_snap,
                )
                self._mutation_log.append(mutation)
                recorded.append(mutation)

            elif m.type == MutationType.REMOVE_EDGE:
                mutation = self.remove_edge(m.target_id)
                recorded.append(mutation)

        batch_mutation = _record_mutation(
            MutationType.BATCH,
            target_id=batch.id,
            metadata={
                "description": batch.description,
                "mutation_count": len(recorded),
                "mutation_ids": [str(r.id) for r in recorded],
            },
        )
        self._mutation_log.append(batch_mutation)

        return recorded

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def node_count(self) -> int:
        """Total number of nodes in the graph (including superseded)."""
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        """Total number of edges in the graph (including expired)."""
        return len(self._edges)

    @property
    def mutation_count(self) -> int:
        """Total number of mutations recorded."""
        return len(self._mutation_log)
