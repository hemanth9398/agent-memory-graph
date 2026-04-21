"""Phase 3 — NodeClusterUpdater (SOM-style node clustering).

After each mutation batch the topology is "self-organised": nodes whose
text representations are semantically similar attract each other by gaining
stronger SIMILARITY edges, while edges between dissimilar nodes are weakened
or removed.  This mirrors the weight-update rule in a Self-Organising Map
(SOM) where units move toward their best-matching unit (BMU).

Algorithm
---------
For every pair of *active* nodes (n_i, n_j):

1. Compute their text-embedding cosine similarity *s*.
2. **Attract** (s ≥ high_threshold): if a SIMILARITY edge already exists,
   increase its semantic weight by *learning_rate*; otherwise create one.
3. **Repel** (s < low_threshold): if a SIMILARITY edge already exists,
   decrease its semantic weight by *learning_rate*.  If the weight drops
   below *prune_threshold*, expire the edge.
4. Nodes in the same "cluster" (connected by high-weight SIMILARITY edges)
   form a natural community that subsequent iterations can exploit.

The updater operates directly on the graph in place; no copy is created.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from tagbrain.core.edge import EdgeKind, EdgeWeight
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.node import Node, NodeStatus
from tagbrain.utils.embedding import EmbeddingBackend, NoOpEmbedding, cosine_similarity


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ClusterConfig:
    """Configuration for :class:`NodeClusterUpdater`."""

    high_threshold: float = 0.75
    """Cosine similarity above which nodes attract (edge weight increases)."""

    low_threshold: float = 0.35
    """Cosine similarity below which nodes repel (edge weight decreases)."""

    learning_rate: float = 0.1
    """How much to adjust the semantic edge weight per update step."""

    prune_threshold: float = 0.05
    """Semantic weight below which a SIMILARITY edge is expired (pruned)."""

    max_new_edges_per_step: int = 20
    """Cap on the number of new SIMILARITY edges created in one update."""


# ---------------------------------------------------------------------------
# ClusterResult
# ---------------------------------------------------------------------------


@dataclass
class ClusterResult:
    """Summary of what the updater changed in a single pass."""

    edges_strengthened: int = 0
    edges_weakened: int = 0
    edges_created: int = 0
    edges_pruned: int = 0

    @property
    def total_changes(self) -> int:
        return (
            self.edges_strengthened
            + self.edges_weakened
            + self.edges_created
            + self.edges_pruned
        )


# ---------------------------------------------------------------------------
# Updater
# ---------------------------------------------------------------------------


class NodeClusterUpdater:
    """SOM-style self-organisation step that rewires SIMILARITY edges.

    Parameters
    ----------
    config:
        Optional :class:`ClusterConfig`.
    embedding_provider:
        Optional embedding backend.  Defaults to :class:`NoOpEmbedding`
        (deterministic SHA-256-based pseudo-embeddings) so the system
        runs without any ML dependency.

    Example
    -------
    >>> from tagbrain.core.graph import TemporalGraph
    >>> from tagbrain.core.node import NodeKind
    >>> from tagbrain.optimization.cluster import NodeClusterUpdater
    >>> g = TemporalGraph()
    >>> g.add_node(NodeKind.IDEA_STATE, "attention mechanism", data={})
    >>> g.add_node(NodeKind.IDEA_STATE, "self attention", data={})
    >>> updater = NodeClusterUpdater()
    >>> result = updater.update(g)
    """

    def __init__(
        self,
        config: Optional[ClusterConfig] = None,
        embedding_provider: Optional[EmbeddingBackend] = None,
    ) -> None:
        self._cfg = config if config is not None else ClusterConfig()
        self._embedding: EmbeddingBackend = (
            embedding_provider if embedding_provider is not None else NoOpEmbedding()
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, graph: TemporalGraph) -> ClusterResult:
        """Run one clustering update pass on *graph* (in place).

        Parameters
        ----------
        graph:
            The graph to reorganise.  Modified in place.

        Returns
        -------
        ClusterResult
            Summary of changes made.
        """
        result = ClusterResult()
        active_nodes = [
            n for n in graph._nodes.values()
            if n.status != NodeStatus.SUPERSEDED
        ]

        if len(active_nodes) < 2:
            return result

        # Pre-compute embeddings for all active nodes
        embeddings: dict = {
            node.id: self._node_embedding(node)
            for node in active_nodes
        }

        # Build an index of existing SIMILARITY edges: (src,tgt) -> edge
        sim_edge_index: dict = {}
        for edge in list(graph._edges.values()):
            if edge.kind == EdgeKind.SIMILARITY and edge.is_active:
                key = (min(edge.source_id, edge.target_id),
                       max(edge.source_id, edge.target_id))
                sim_edge_index[key] = edge

        new_edges_this_step = 0

        for i, n_i in enumerate(active_nodes):
            for j in range(i + 1, len(active_nodes)):
                n_j = active_nodes[j]

                sim = cosine_similarity(embeddings[n_i.id], embeddings[n_j.id])
                key = (min(n_i.id, n_j.id),
                       max(n_i.id, n_j.id))
                existing_edge = sim_edge_index.get(key)

                if sim >= self._cfg.high_threshold:
                    if existing_edge is not None:
                        # Strengthen existing edge
                        new_sem = min(
                            1.0,
                            existing_edge.weight.semantic + self._cfg.learning_rate,
                        )
                        existing_edge.reweight(
                            EdgeWeight(
                                structural=existing_edge.weight.structural,
                                semantic=new_sem,
                                temporal=existing_edge.weight.temporal,
                                confidence=min(1.0, existing_edge.weight.confidence + 0.05),
                            )
                        )
                        result.edges_strengthened += 1
                    elif new_edges_this_step < self._cfg.max_new_edges_per_step:
                        # Create a new SIMILARITY edge
                        graph.add_edge(
                            source_id=n_i.id,
                            target_id=n_j.id,
                            kind=EdgeKind.SIMILARITY,
                            weight=EdgeWeight(
                                structural=0.5,
                                semantic=min(1.0, sim),
                                temporal=0.0,
                                confidence=0.7,
                            ),
                        )
                        new_edges_this_step += 1
                        result.edges_created += 1

                elif sim < self._cfg.low_threshold and existing_edge is not None:
                    # Weaken the edge
                    new_sem = max(
                        0.0,
                        existing_edge.weight.semantic - self._cfg.learning_rate,
                    )
                    if new_sem < self._cfg.prune_threshold:
                        # Prune: expire the edge
                        graph.remove_edge(existing_edge.id)
                        del sim_edge_index[key]
                        result.edges_pruned += 1
                    else:
                        existing_edge.reweight(
                            EdgeWeight(
                                structural=existing_edge.weight.structural,
                                semantic=new_sem,
                                temporal=existing_edge.weight.temporal,
                                confidence=max(0.0, existing_edge.weight.confidence - 0.05),
                            )
                        )
                        result.edges_weakened += 1

        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _node_embedding(self, node: Node) -> list[float]:
        """Embed a node using its label, kind, and top data fields."""
        parts = [node.label, node.kind.value]
        current = node.current
        if current is not None:
            for key in sorted(current.data.keys())[:3]:
                parts.append(f"{key}={current.data[key]}")
        text = " ".join(parts)
        return self._embedding.embed(text)
