"""Phase 4 — GraphOutputExtractor.

Reads a converged (or partially converged) :class:`TemporalGraph` and
produces a structured *reasoning trace* — the critical path from input
concept nodes to the root/output checkpoint, annotated with the highest-
weight edges that form the "answer" the graph has synthesised.

Output structure
----------------
* **critical_path**: ordered list of (node_label, node_kind, edge_kind,
  edge_weight) tuples tracing from the highest-weight input node to the
  root/output checkpoint.
* **top_concepts**: the IDEA_STATE nodes ranked by their aggregate
  outgoing edge weight — proxy for "importance" in the final answer.
* **answer_summary**: a plain-text sentence assembled from the top
  concepts and their relationships.
* **graph_stats**: lightweight statistics about the final graph.

The extractor is intentionally read-only; it never modifies the graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
from uuid import UUID

from tagbrain.core.edge import Edge, EdgeKind
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.node import Node, NodeKind, NodeStatus


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class PathStep:
    """A single step in the reasoning trace."""

    node_label: str
    node_kind: str
    edge_to_next_kind: Optional[str]
    edge_to_next_weight: float


@dataclass
class ConceptRank:
    """A ranked concept node with its aggregate influence score."""

    label: str
    node_id: UUID
    score: float
    """Aggregate outgoing edge weight — higher means more influential."""


@dataclass
class GraphStats:
    """Lightweight statistics about the final graph."""

    total_nodes: int
    active_nodes: int
    total_edges: int
    active_edges: int
    concept_nodes: int
    task_nodes: int
    mutation_count: int


@dataclass
class ExtractionResult:
    """The structured output from :class:`GraphOutputExtractor.extract`."""

    critical_path: list[PathStep]
    top_concepts: list[ConceptRank]
    answer_summary: str
    graph_stats: GraphStats


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------


class GraphOutputExtractor:
    """Extracts a structured reasoning trace from a (converged) graph.

    Parameters
    ----------
    top_k:
        How many top concept nodes to include in the ranked output.

    Example
    -------
    >>> from tagbrain.agents.output_extractor import GraphOutputExtractor
    >>> extractor = GraphOutputExtractor()
    >>> result = extractor.extract(converged_graph)
    >>> print(result.answer_summary)
    """

    def __init__(self, top_k: int = 5) -> None:
        self._top_k = top_k

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, graph: TemporalGraph) -> ExtractionResult:
        """Extract a reasoning trace from *graph*.

        Parameters
        ----------
        graph:
            The (converged) temporal graph to analyse.

        Returns
        -------
        ExtractionResult
            Structured output including the critical path, concept ranking,
            and a plain-text summary.
        """
        active_nodes = [
            n for n in graph._nodes.values()
            if n.status != NodeStatus.SUPERSEDED
        ]
        active_edges = graph.active_edges()

        # --- find root/output node ------------------------------------------
        root = self._find_root(active_nodes)

        # --- rank concepts --------------------------------------------------
        top_concepts = self._rank_concepts(active_nodes, active_edges)

        # --- trace critical path from best input node to root ---------------
        critical_path = self._trace_critical_path(
            graph=graph,
            active_edges=active_edges,
            top_concepts=top_concepts,
            root=root,
        )

        # --- assemble answer summary ----------------------------------------
        answer_summary = self._build_summary(top_concepts, critical_path, root)

        # --- graph stats ----------------------------------------------------
        stats = GraphStats(
            total_nodes=graph.node_count,
            active_nodes=len(active_nodes),
            total_edges=graph.edge_count,
            active_edges=len(active_edges),
            concept_nodes=sum(1 for n in active_nodes if n.kind == NodeKind.IDEA_STATE),
            task_nodes=sum(1 for n in active_nodes if n.kind == NodeKind.TASK_STATE),
            mutation_count=graph.mutation_count,
        )

        return ExtractionResult(
            critical_path=critical_path,
            top_concepts=top_concepts[: self._top_k],
            answer_summary=answer_summary,
            graph_stats=stats,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _find_root(self, active_nodes: list[Node]) -> Optional[Node]:
        """Return the node tagged as 'output'/'root' or the first TASK_STATE."""
        for node in active_nodes:
            if "output" in node.tags or "root" in node.tags:
                return node
        for node in active_nodes:
            if node.kind == NodeKind.TASK_STATE:
                return node
        return active_nodes[0] if active_nodes else None

    def _rank_concepts(
        self,
        active_nodes: list[Node],
        active_edges: list[Edge],
    ) -> list[ConceptRank]:
        """Rank IDEA_STATE nodes by aggregate outgoing edge semantic weight."""
        # Build outgoing weight index
        outgoing_weight: dict[UUID, float] = {}
        for edge in active_edges:
            w = edge.weight.semantic + edge.weight.structural * 0.3
            outgoing_weight[edge.source_id] = (
                outgoing_weight.get(edge.source_id, 0.0) + w
            )

        concept_nodes = [
            n for n in active_nodes if n.kind == NodeKind.IDEA_STATE
        ]

        ranked = sorted(
            concept_nodes,
            key=lambda n: outgoing_weight.get(n.id, 0.0),
            reverse=True,
        )

        return [
            ConceptRank(
                label=n.label,
                node_id=n.id,
                score=outgoing_weight.get(n.id, 0.0),
            )
            for n in ranked
        ]

    def _trace_critical_path(
        self,
        graph: TemporalGraph,
        active_edges: list[Edge],
        top_concepts: list[ConceptRank],
        root: Optional[Node],
    ) -> list[PathStep]:
        """Trace the highest-weight path from the top input concept to root.

        Uses a greedy best-first walk: at each node, follow the outgoing
        active edge with the highest composite weight until the root is
        reached or no more progress is possible.
        """
        if not top_concepts or root is None:
            return []

        # Build outgoing adjacency: node_id -> list[(target_id, edge)]
        adj: dict[UUID, list[tuple[UUID, Edge]]] = {}
        for edge in active_edges:
            adj.setdefault(edge.source_id, []).append((edge.target_id, edge))

        start_id = top_concepts[0].node_id
        path_steps: list[PathStep] = []
        visited: set[UUID] = set()

        current_id: Optional[UUID] = start_id

        while current_id is not None and current_id not in visited:
            visited.add(current_id)
            current_node = graph.get_node(current_id)
            if current_node is None:
                break

            # Find the best outgoing edge
            neighbours = adj.get(current_id, [])
            best_target: Optional[UUID] = None
            best_edge: Optional[Edge] = None
            best_weight = -1.0

            for target_id, edge in neighbours:
                w = edge.weight.semantic + edge.weight.structural * 0.5 + edge.weight.confidence * 0.2
                if w > best_weight:
                    best_weight = w
                    best_target = target_id
                    best_edge = edge

            if best_edge is None:
                # Dead end — record final node and stop
                path_steps.append(
                    PathStep(
                        node_label=current_node.label,
                        node_kind=current_node.kind.value,
                        edge_to_next_kind=None,
                        edge_to_next_weight=0.0,
                    )
                )
                break

            path_steps.append(
                PathStep(
                    node_label=current_node.label,
                    node_kind=current_node.kind.value,
                    edge_to_next_kind=best_edge.kind.value,
                    edge_to_next_weight=round(best_weight, 4),
                )
            )

            if best_target == root.id:
                # Append the root as the terminal step
                path_steps.append(
                    PathStep(
                        node_label=root.label,
                        node_kind=root.kind.value,
                        edge_to_next_kind=None,
                        edge_to_next_weight=0.0,
                    )
                )
                break

            current_id = best_target

        return path_steps

    def _build_summary(
        self,
        top_concepts: list[ConceptRank],
        critical_path: list[PathStep],
        root: Optional[Node],
    ) -> str:
        """Assemble a plain-English summary from the extraction results."""
        if not top_concepts and root is None:
            return "No concepts or task root found in graph."

        top_labels = [c.label for c in top_concepts[: self._top_k]]
        task_label = root.label[:80] if root else "unknown task"

        if not top_labels:
            return f"Task: {task_label}. No concept nodes found."

        concept_list = ", ".join(top_labels[:3])
        extra = f" and {len(top_labels) - 3} more" if len(top_labels) > 3 else ""

        path_len = len(critical_path)
        path_note = (
            f" Reasoning trace: {path_len} steps."
            if path_len > 1
            else " (No reasoning path found.)"
        )

        return (
            f"Task: \"{task_label}\". "
            f"Key concepts: {concept_list}{extra}.{path_note}"
        )
