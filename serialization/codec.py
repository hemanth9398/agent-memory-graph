from __future__ import annotations

from datetime import datetime
from typing import Any, Optional
from uuid import UUID

from tagbrain.core.edge import Edge, EdgeKind, EdgeWeight
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.mutation import Mutation, MutationType
from tagbrain.core.node import Node, NodeKind, NodeStatus, NodeVersion


class GraphCodec:
    """JSON-compatible serialization and deserialization for all graph types.

    Every ``encode_*`` method returns a plain ``dict`` ready for
    ``json.dump``.  Every ``decode_*`` method accepts a plain ``dict``
    (e.g. from ``json.load``) and reconstructs the corresponding object.
    """

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def encode_graph(self, graph: TemporalGraph) -> dict[str, Any]:
        """Serialize a :class:`TemporalGraph` to a JSON-compatible dict."""
        return {
            "graph_id": graph.graph_id,
            "created_at": self._encode_datetime(graph.created_at),
            "nodes": [self.encode_node(n) for n in graph._nodes.values()],
            "edges": [self.encode_edge(e) for e in graph._edges.values()],
            "mutations": [self.encode_mutation(m) for m in graph._mutation_log],
        }

    def encode_node(self, node: Node) -> dict[str, Any]:
        """Serialize a :class:`Node` to a JSON-compatible dict."""
        versions: list[dict[str, Any]] = []
        for v in node.versions:
            versions.append({
                "version_id": self._encode_uuid(v.version_id),
                "timestamp": self._encode_datetime(v.timestamp),
                "data": dict(v.data),
                "status": v.status.value,
                "metadata": dict(v.metadata),
                "parent_version": self._encode_uuid(v.parent_version) if v.parent_version is not None else None,
            })
        return {
            "id": self._encode_uuid(node.id),
            "kind": node.kind.value,
            "label": node.label,
            "tags": sorted(node.tags),
            "created_at": self._encode_datetime(node.created_at),
            "versions": versions,
        }

    def encode_edge(self, edge: Edge) -> dict[str, Any]:
        """Serialize an :class:`Edge` to a JSON-compatible dict."""
        return {
            "id": self._encode_uuid(edge.id),
            "source_id": self._encode_uuid(edge.source_id),
            "target_id": self._encode_uuid(edge.target_id),
            "kind": edge.kind.value,
            "weight": {
                "structural": edge.weight.structural,
                "semantic": edge.weight.semantic,
                "temporal": edge.weight.temporal,
                "confidence": edge.weight.confidence,
            },
            "created_at": self._encode_datetime(edge.created_at),
            "expired_at": self._encode_datetime(edge.expired_at) if edge.expired_at is not None else None,
            "metadata": dict(edge.metadata),
        }

    def encode_mutation(self, mutation: Mutation) -> dict[str, Any]:
        """Serialize a :class:`Mutation` to a JSON-compatible dict."""
        return {
            "id": self._encode_uuid(mutation.id),
            "type": mutation.type.value,
            "timestamp": self._encode_datetime(mutation.timestamp),
            "target_id": self._encode_uuid(mutation.target_id),
            "before_state": mutation.before_state,
            "after_state": mutation.after_state,
            "source": mutation.source,
            "metadata": mutation.metadata,
        }

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    def decode_graph(self, data: dict[str, Any]) -> TemporalGraph:
        """Reconstruct a :class:`TemporalGraph` from a serialized dict.

        Nodes and edges are inserted directly into the graph's internal
        data structures so that no spurious mutations are recorded and all
        original UUIDs are preserved.
        """
        graph = TemporalGraph(
            graph_id=data.get("graph_id", ""),
            created_at=self._decode_datetime(data["created_at"]) if "created_at" in data else datetime.min,
        )

        # Rebuild nodes
        for node_data in data.get("nodes", []):
            node = self.decode_node(node_data)
            graph._nodes[node.id] = node
            graph._adj[node.id] = set()
            graph._rev[node.id] = set()

        # Rebuild edges and adjacency lists
        for edge_data in data.get("edges", []):
            edge = self.decode_edge(edge_data)
            graph._edges[edge.id] = edge
            if edge.is_active:
                graph._adj.setdefault(edge.source_id, set()).add((edge.target_id, edge.id))
                graph._rev.setdefault(edge.target_id, set()).add((edge.source_id, edge.id))

        # Rebuild mutation log
        for mutation_data in data.get("mutations", []):
            mutation = self.decode_mutation(mutation_data)
            graph._mutation_log.append(mutation)

        return graph

    def decode_node(self, data: dict[str, Any]) -> Node:
        """Reconstruct a :class:`Node` with all of its versions."""
        node = Node(
            kind=NodeKind(data["kind"]),
            label=data["label"],
            id=self._decode_uuid(data["id"]),
            created_at=self._decode_datetime(data["created_at"]) if "created_at" in data else datetime.min,
            tags=set(data.get("tags", [])),
        )

        for v_data in data.get("versions", []):
            version = NodeVersion(
                version_id=self._decode_uuid(v_data["version_id"]),
                timestamp=self._decode_datetime(v_data["timestamp"]),
                data=dict(v_data.get("data", {})),
                status=NodeStatus(v_data["status"]),
                metadata=dict(v_data.get("metadata", {})),
                parent_version=self._decode_uuid(v_data["parent_version"]) if v_data.get("parent_version") is not None else None,
            )
            node.versions.append(version)

        return node

    def decode_edge(self, data: dict[str, Any]) -> Edge:
        """Reconstruct an :class:`Edge` with its weight."""
        weight_data = data.get("weight", {})
        weight = EdgeWeight(
            structural=weight_data.get("structural", 1.0),
            semantic=weight_data.get("semantic", 0.0),
            temporal=weight_data.get("temporal", 0.0),
            confidence=weight_data.get("confidence", 1.0),
        )

        expired_at_raw = data.get("expired_at")
        expired_at: Optional[datetime] = None
        if expired_at_raw is not None:
            expired_at = self._decode_datetime(expired_at_raw)

        return Edge(
            source_id=self._decode_uuid(data["source_id"]),
            target_id=self._decode_uuid(data["target_id"]),
            kind=EdgeKind(data["kind"]),
            id=self._decode_uuid(data["id"]),
            weight=weight,
            created_at=self._decode_datetime(data["created_at"]) if "created_at" in data else datetime.min,
            expired_at=expired_at,
            metadata=dict(data.get("metadata", {})),
        )

    def decode_mutation(self, data: dict[str, Any]) -> Mutation:
        """Reconstruct a :class:`Mutation` from a serialized dict."""
        return Mutation(
            id=self._decode_uuid(data["id"]),
            type=MutationType(data["type"]),
            timestamp=self._decode_datetime(data["timestamp"]),
            target_id=self._decode_uuid(data["target_id"]),
            before_state=data.get("before_state"),
            after_state=data.get("after_state"),
            source=data.get("source", ""),
            metadata=data.get("metadata", {}),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _encode_uuid(u: UUID) -> str:
        return str(u)

    @staticmethod
    def _decode_uuid(s: str) -> UUID:
        return UUID(s)

    @staticmethod
    def _encode_datetime(dt: datetime) -> str:
        return dt.isoformat()

    @staticmethod
    def _decode_datetime(s: str) -> datetime:
        return datetime.fromisoformat(s)
