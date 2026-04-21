from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
from uuid import UUID

from tagbrain.core.edge import EdgeKind
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.mutation import GraphDiff
from tagbrain.core.node import Node, NodeKind


@dataclass
class EditOperation:
    """A single edit operation describing one step of a graph transformation."""

    op_type: str  # "insert_node", "delete_node", "insert_edge", "delete_edge", "substitute_node"
    node_id: Optional[UUID] = None
    edge_id: Optional[UUID] = None
    cost: float = 1.0
    details: dict = field(default_factory=dict)


class StructuralDivergence:
    """Computes structural distance between two temporal graphs.

    Uses the graph's built-in diff mechanism to compare node and edge
    topologies, then normalizes the result into a [0, 1] score.
    """

    def compute(self, current: TemporalGraph, target: TemporalGraph) -> float:
        """Return normalized structural distance in [0, 1].

        The distance is the edit distance from the diff divided by the total
        number of distinct structural elements across both graphs.  If both
        graphs are empty the distance is 0.0.
        """
        diff = current.diff(target)
        edit_dist = diff.edit_distance

        # Total elements: unique nodes + unique edges across both graphs
        current_node_keys: set[tuple[str, NodeKind]] = {
            (n.label, n.kind) for n in current._nodes.values()
        }
        target_node_keys: set[tuple[str, NodeKind]] = {
            (n.label, n.kind) for n in target._nodes.values()
        }

        current_edge_keys: set[tuple[UUID, UUID, EdgeKind]] = {
            (e.source_id, e.target_id, e.kind) for e in current._edges.values()
        }
        target_edge_keys: set[tuple[UUID, UUID, EdgeKind]] = {
            (e.source_id, e.target_id, e.kind) for e in target._edges.values()
        }

        total_elements = len(current_node_keys | target_node_keys) + len(
            current_edge_keys | target_edge_keys
        )

        if total_elements == 0:
            return 0.0

        return min(1.0, edit_dist / total_elements)

    def node_alignment(
        self, current: TemporalGraph, target: TemporalGraph
    ) -> dict[UUID, Optional[UUID]]:
        """Match current nodes to target nodes by (label, kind).

        Returns a mapping of current_node_id -> target_node_id.  If a current
        node has no counterpart in the target the value is ``None``.
        """
        target_lookup: dict[tuple[str, NodeKind], UUID] = {
            (n.label, n.kind): n.id for n in target._nodes.values()
        }

        alignment: dict[UUID, Optional[UUID]] = {}
        for node in current._nodes.values():
            key = (node.label, node.kind)
            alignment[node.id] = target_lookup.get(key)

        return alignment

    def edit_operations(
        self, current: TemporalGraph, target: TemporalGraph
    ) -> list[EditOperation]:
        """Convert a graph diff into a list of :class:`EditOperation` objects."""
        diff: GraphDiff = current.diff(target)
        ops: list[EditOperation] = []

        # Nodes that exist in target but not in current -> insert
        for node_id in diff.added_nodes:
            target_node = target.get_node(node_id)
            details: dict = {}
            if target_node is not None:
                details = {
                    "label": target_node.label,
                    "kind": target_node.kind.value,
                }
            ops.append(
                EditOperation(
                    op_type="insert_node",
                    node_id=node_id,
                    cost=1.0,
                    details=details,
                )
            )

        # Nodes that exist in current but not in target -> delete
        for node_id in diff.removed_nodes:
            current_node = current.get_node(node_id)
            details = {}
            if current_node is not None:
                details = {
                    "label": current_node.label,
                    "kind": current_node.kind.value,
                }
            ops.append(
                EditOperation(
                    op_type="delete_node",
                    node_id=node_id,
                    cost=1.0,
                    details=details,
                )
            )

        # Nodes present in both but with different state -> substitute
        for node_id, before_state, after_state in diff.modified_nodes:
            ops.append(
                EditOperation(
                    op_type="substitute_node",
                    node_id=node_id,
                    cost=0.5,
                    details={"before": before_state, "after": after_state},
                )
            )

        # Edges that exist in target but not in current -> insert
        for edge_id in diff.added_edges:
            target_edge = target.get_edge(edge_id)
            details = {}
            if target_edge is not None:
                details = {
                    "source_id": str(target_edge.source_id),
                    "target_id": str(target_edge.target_id),
                    "kind": target_edge.kind.value,
                }
            ops.append(
                EditOperation(
                    op_type="insert_edge",
                    edge_id=edge_id,
                    cost=1.0,
                    details=details,
                )
            )

        # Edges that exist in current but not in target -> delete
        for edge_id in diff.removed_edges:
            current_edge = current.get_edge(edge_id)
            details = {}
            if current_edge is not None:
                details = {
                    "source_id": str(current_edge.source_id),
                    "target_id": str(current_edge.target_id),
                    "kind": current_edge.kind.value,
                }
            ops.append(
                EditOperation(
                    op_type="delete_edge",
                    edge_id=edge_id,
                    cost=1.0,
                    details=details,
                )
            )

        return ops
