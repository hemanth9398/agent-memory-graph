from __future__ import annotations

import math
from typing import Optional
from uuid import UUID

from tagbrain.core.graph import TemporalGraph
from tagbrain.core.node import Node
from tagbrain.utils.embedding import (
    EmbeddingBackend,
    NoOpEmbedding,
    cosine_similarity,
)


def _node_to_text(node: Node) -> str:
    """Concatenate label, kind, status, and data keys into a text representation."""
    parts: list[str] = [node.label, node.kind.value]

    current = node.current
    if current is not None:
        parts.append(current.status.value)
        for key in sorted(current.data.keys()):
            value = current.data[key]
            parts.append(f"{key}={value}")

    return " ".join(parts)


class SemanticDivergence:
    """Measures semantic distance between aligned node pairs in two graphs.

    Uses an embedding backend (defaulting to :class:`NoOpEmbedding`) to
    convert node text representations into vectors, then computes cosine
    similarity to quantify how semantically close corresponding nodes are.
    """

    def __init__(self, embedding_provider: Optional[EmbeddingBackend] = None) -> None:
        self._embedding: EmbeddingBackend = (
            embedding_provider if embedding_provider is not None else NoOpEmbedding()
        )

    def compute(
        self,
        current: TemporalGraph,
        target: TemporalGraph,
        alignment: dict[UUID, Optional[UUID]],
    ) -> float:
        """Average semantic distance across aligned node pairs in [0, 1].

        For each aligned pair the distance is ``1 - cosine_similarity``.
        If there are no aligned pairs the distance is 1.0 (maximally divergent).
        """
        distances: list[float] = []

        for current_id, target_id in alignment.items():
            if target_id is None:
                continue

            current_node = current.get_node(current_id)
            target_node = target.get_node(target_id)

            if current_node is None or target_node is None:
                continue

            similarity = self.node_similarity(current_node, target_node)
            distances.append(1.0 - similarity)

        if not distances:
            return 1.0

        return sum(distances) / len(distances)

    def node_similarity(self, node_a: Node, node_b: Node) -> float:
        """Cosine similarity between embeddings of two nodes' text representations.

        Returns a value in [-1, 1], though in practice embeddings from
        :class:`NoOpEmbedding` tend to produce values in [0, 1].
        """
        text_a = _node_to_text(node_a)
        text_b = _node_to_text(node_b)

        vec_a = self._embedding.embed(text_a)
        vec_b = self._embedding.embed(text_b)

        return cosine_similarity(vec_a, vec_b)

    def find_semantic_matches(
        self,
        node: Node,
        candidates: list[Node],
        threshold: float = 0.7,
    ) -> list[tuple[Node, float]]:
        """Find candidate nodes whose similarity to *node* exceeds *threshold*.

        Returns a list of ``(candidate_node, similarity)`` tuples sorted by
        descending similarity.
        """
        matches: list[tuple[Node, float]] = []

        node_text = _node_to_text(node)
        node_vec = self._embedding.embed(node_text)

        for candidate in candidates:
            candidate_text = _node_to_text(candidate)
            candidate_vec = self._embedding.embed(candidate_text)

            sim = cosine_similarity(node_vec, candidate_vec)
            if sim >= threshold:
                matches.append((candidate, sim))

        matches.sort(key=lambda pair: pair[1], reverse=True)
        return matches
