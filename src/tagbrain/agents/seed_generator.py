"""Phase 1 — GraphSeedGenerator.

Takes a free-text question/task and builds an initial :class:`TemporalGraph`
with representative concept nodes and causal/semantic edges.  This "seed"
graph is the v0 reference — the prior against which all future mutations
are measured (analogous to the reference policy in PPO).

The generator is entirely heuristic (no external model required) so the
system runs with zero external dependencies by default.

Algorithm
---------
1. Normalise the text: lower-case, strip punctuation, split on whitespace.
2. Filter out common stop-words to retain meaningful *concept tokens*.
3. For each concept, create an ``IDEA_STATE`` node whose data records the
   concept and its term-frequency weight.
4. Create a root ``TASK_STATE`` node representing the whole question.
5. Wire every concept node to the root via a ``CAUSAL`` edge whose semantic
   weight reflects how "central" the concept is (its normalised frequency).
6. Co-occurrence: pairs of concepts that appear within a configurable window
   are linked by ``SIMILARITY`` edges so that topically-related terms cluster.
7. Mark the first/most-frequent concept node as the ``INPUT`` and the root
   as the ``OUTPUT`` checkpoint so the extractor (Phase 4) can anchor paths.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, field
from typing import Optional

from tagbrain.core.edge import EdgeKind, EdgeWeight
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.node import NodeKind, NodeStatus

# ---------------------------------------------------------------------------
# Stop-word list (common English function words)
# ---------------------------------------------------------------------------

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "up", "about", "into", "through", "during",
        "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
        "do", "does", "did", "will", "would", "could", "should", "may", "might",
        "it", "its", "this", "that", "these", "those", "i", "you", "he", "she",
        "we", "they", "what", "which", "who", "whom", "how", "when", "where",
        "why", "can", "not", "no", "so", "if", "then", "than", "as", "just",
        "more", "also", "very", "too", "some", "any", "all", "each", "every",
        "my", "your", "his", "her", "our", "their", "own", "out", "get",
    }
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class SeedConfig:
    """Configuration for :class:`GraphSeedGenerator`."""

    max_concepts: int = 10
    """Maximum number of concept nodes to create."""

    cooccurrence_window: int = 3
    """Token window within which two concepts are considered co-occurring."""

    min_concept_length: int = 3
    """Minimum character length for a token to be considered a concept."""

    similarity_threshold: float = 0.3
    """Minimum normalised co-occurrence frequency to add a SIMILARITY edge."""


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


@dataclass
class SeedResult:
    """The output of :class:`GraphSeedGenerator.generate`."""

    graph: TemporalGraph
    """The seeded :class:`TemporalGraph`."""

    root_node_id: object
    """UUID of the root TASK_STATE node representing the whole task."""

    concept_node_ids: list
    """UUIDs of the IDEA_STATE concept nodes, ordered by descending frequency."""

    concept_tokens: list[str]
    """Concept token strings in the same order as *concept_node_ids*."""


class GraphSeedGenerator:
    """Converts a free-text question/task into a structured :class:`TemporalGraph`.

    Parameters
    ----------
    config:
        Optional :class:`SeedConfig`.  Defaults are reasonable for most tasks.

    Example
    -------
    >>> gen = GraphSeedGenerator()
    >>> result = gen.generate("How does attention mechanism work in transformers?")
    >>> g = result.graph
    >>> print(g.node_count, "nodes,", g.edge_count, "edges")
    """

    def __init__(self, config: Optional[SeedConfig] = None) -> None:
        self._cfg = config if config is not None else SeedConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, question: str) -> SeedResult:
        """Build and return a seed :class:`TemporalGraph` from *question*.

        Parameters
        ----------
        question:
            Free-text question or task description.

        Returns
        -------
        SeedResult
            Contains the graph plus metadata needed by downstream phases.
        """
        tokens = self._tokenise(question)
        concept_freq = self._extract_concepts(tokens)
        ordered_concepts = sorted(
            concept_freq.items(), key=lambda kv: kv[1], reverse=True
        )[: self._cfg.max_concepts]

        total_freq = sum(freq for _, freq in ordered_concepts) or 1

        graph = TemporalGraph()

        # --- root node (represents the whole task) ----------------------
        root = graph.add_node(
            kind=NodeKind.TASK_STATE,
            label=question[:120],
            data={
                "role": "root",
                "question": question,
                "concept_count": len(ordered_concepts),
            },
            status=NodeStatus.PENDING,
            tags={"root", "task"},
        )

        # --- concept nodes -----------------------------------------------
        concept_node_ids: list = []
        concept_token_list: list[str] = []
        node_by_concept: dict[str, object] = {}

        for rank, (concept, freq) in enumerate(ordered_concepts):
            normalised_weight = freq / total_freq
            node = graph.add_node(
                kind=NodeKind.IDEA_STATE,
                label=concept,
                data={
                    "concept": concept,
                    "frequency": freq,
                    "weight": normalised_weight,
                    "rank": rank,
                },
                status=NodeStatus.ACTIVE,
                tags={"concept"},
            )
            concept_node_ids.append(node.id)
            concept_token_list.append(concept)
            node_by_concept[concept] = node.id

            # CAUSAL edge: concept feeds into the root/task node
            graph.add_edge(
                source_id=node.id,
                target_id=root.id,
                kind=EdgeKind.CAUSAL,
                weight=EdgeWeight(
                    structural=1.0,
                    semantic=min(1.0, normalised_weight * 2),
                    temporal=0.0,
                    confidence=0.9,
                ),
            )

        # --- co-occurrence SIMILARITY edges -------------------------------
        self._add_cooccurrence_edges(
            graph,
            tokens=tokens,
            node_by_concept=node_by_concept,
            total_tokens=len(tokens),
        )

        # --- mark first concept as INPUT, root as OUTPUT CHECKPOINT ------
        if concept_node_ids:
            first_id = concept_node_ids[0]
            first_node = graph.get_node(first_id)
            if first_node is not None:
                first_node.tags.add("input")

        root.tags.add("output")
        root.tags.add("checkpoint")

        return SeedResult(
            graph=graph,
            root_node_id=root.id,
            concept_node_ids=concept_node_ids,
            concept_tokens=concept_token_list,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _tokenise(self, text: str) -> list[str]:
        """Lower-case, strip punctuation, and split *text* into tokens."""
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        return [t for t in text.split() if t]

    def _extract_concepts(self, tokens: list[str]) -> dict[str, int]:
        """Count token frequencies, filtering stop-words and short tokens."""
        freq: dict[str, int] = {}
        for tok in tokens:
            if tok in _STOP_WORDS:
                continue
            if len(tok) < self._cfg.min_concept_length:
                continue
            freq[tok] = freq.get(tok, 0) + 1
        return freq

    def _add_cooccurrence_edges(
        self,
        graph: TemporalGraph,
        tokens: list[str],
        node_by_concept: dict[str, object],
        total_tokens: int,
    ) -> None:
        """Add SIMILARITY edges for pairs of concepts that co-occur within the window."""
        concepts_in_order = [
            t for t in tokens if t in node_by_concept
        ]

        # Count co-occurrence pairs
        cooc: dict[tuple[str, str], int] = {}
        window = self._cfg.cooccurrence_window
        for i, ci in enumerate(concepts_in_order):
            for j in range(i + 1, min(i + window + 1, len(concepts_in_order))):
                cj = concepts_in_order[j]
                if ci == cj:
                    continue
                pair = (min(ci, cj), max(ci, cj))
                cooc[pair] = cooc.get(pair, 0) + 1

        if not cooc:
            return

        max_cooc = max(cooc.values())

        for (ci, cj), count in cooc.items():
            norm = count / max_cooc
            if norm < self._cfg.similarity_threshold:
                continue
            src = node_by_concept[ci]
            tgt = node_by_concept[cj]
            graph.add_edge(
                source_id=src,
                target_id=tgt,
                kind=EdgeKind.SIMILARITY,
                weight=EdgeWeight(
                    structural=0.5,
                    semantic=min(1.0, norm),
                    temporal=0.0,
                    confidence=0.7,
                ),
            )
