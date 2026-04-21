from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import UUID

from tagbrain.core.node import NodeKind, NodeStatus


@dataclass
class MemoryEntry:
    """A single entry in working memory representing a graph node with relevance scores."""

    node_id: UUID
    kind: NodeKind
    summary: str
    relevance_score: float
    recency_score: float
    data: dict[str, Any]

    @property
    def combined_score(self) -> float:
        """Weighted combination of relevance and recency."""
        return 0.6 * self.relevance_score + 0.4 * self.recency_score


class WorkingMemory:
    """A bounded working-memory buffer that provides recall, attention, and decay
    over graph nodes.

    Provides context-stack management, text-based recall with combined
    relevance + recency scoring, explicit attention boosting, and time-based
    decay of attention weights.
    """

    def __init__(self, brain: Any, capacity: int = 50) -> None:
        # We import AgentBrain inside the type annotation only (via string)
        # to avoid a circular import; at runtime ``brain`` is an AgentBrain.
        self._brain = brain
        self._capacity = capacity
        self._attention_weights: dict[UUID, float] = {}
        self._context_stack: list[str] = []
        self._access_timestamps: dict[UUID, datetime] = {}

    # ------------------------------------------------------------------
    # Context stack
    # ------------------------------------------------------------------

    def push_context(self, context: str) -> None:
        """Push a context string onto the stack."""
        self._context_stack.append(context)

    def pop_context(self) -> Optional[str]:
        """Pop and return the most recent context, or ``None`` if empty."""
        if not self._context_stack:
            return None
        return self._context_stack.pop()

    # ------------------------------------------------------------------
    # Recall
    # ------------------------------------------------------------------

    def recall(self, query: str, limit: int = 10) -> list[MemoryEntry]:
        """Search active nodes, score by text similarity and recency, return top-N.

        Text similarity is computed via a simple token-overlap measure (Jaccard
        similarity on lowercased word tokens).  Recency is derived from the
        node's creation timestamp relative to the current time.

        Parameters
        ----------
        query:
            The search text to match against node labels and data.
        limit:
            Maximum number of entries to return.

        Returns
        -------
        list[MemoryEntry]
            Matching entries sorted by combined score (descending).
        """
        now = datetime.now(timezone.utc)
        query_tokens = _tokenize(query)
        entries: list[MemoryEntry] = []

        active_nodes = self._brain.current_graph.active_nodes()

        for node in active_nodes:
            current_version = node.current
            if current_version is None:
                continue

            # Build the text corpus for this node
            text_parts = [node.label]
            for value in current_version.data.values():
                text_parts.append(str(value))
            node_text = " ".join(text_parts)

            # Relevance: token-overlap (Jaccard) similarity
            node_tokens = _tokenize(node_text)
            relevance = _jaccard_similarity(query_tokens, node_tokens)

            # Recency: exponential decay based on age in hours
            age_seconds = max(0.0, (now - node.created_at).total_seconds())
            age_hours = age_seconds / 3600.0
            recency = 1.0 / (1.0 + age_hours)

            # Boost by attention weight if present
            attention = self._attention_weights.get(node.id, 0.0)
            relevance = min(1.0, relevance + 0.3 * attention)

            entry = MemoryEntry(
                node_id=node.id,
                kind=node.kind,
                summary=node.label,
                relevance_score=relevance,
                recency_score=recency,
                data=dict(current_version.data),
            )
            entries.append(entry)

        # Sort by combined score descending
        entries.sort(key=lambda e: e.combined_score, reverse=True)

        # Respect capacity
        effective_limit = min(limit, self._capacity)
        return entries[:effective_limit]

    # ------------------------------------------------------------------
    # Attention management
    # ------------------------------------------------------------------

    def attend(self, node_id: UUID, weight: float = 1.0) -> None:
        """Boost the attention weight for a specific node.

        Parameters
        ----------
        node_id:
            The UUID of the node to attend to.
        weight:
            The attention weight to add (defaults to 1.0).
        """
        current = self._attention_weights.get(node_id, 0.0)
        self._attention_weights[node_id] = current + weight
        self._access_timestamps[node_id] = datetime.now(timezone.utc)

    def forget(self, node_id: UUID) -> None:
        """Remove a node from the attention map."""
        self._attention_weights.pop(node_id, None)
        self._access_timestamps.pop(node_id, None)

    def get_active_context(self) -> list[MemoryEntry]:
        """Return memory entries for all nodes with positive attention weights.

        Returns
        -------
        list[MemoryEntry]
            Entries for attended nodes, sorted by attention weight (descending).
        """
        now = datetime.now(timezone.utc)
        entries: list[MemoryEntry] = []

        for node_id, weight in self._attention_weights.items():
            if weight <= 0.0:
                continue

            node = self._brain.current_graph.get_node(node_id)
            if node is None:
                continue

            current_version = node.current
            if current_version is None:
                continue

            age_seconds = max(0.0, (now - node.created_at).total_seconds())
            age_hours = age_seconds / 3600.0
            recency = 1.0 / (1.0 + age_hours)

            entry = MemoryEntry(
                node_id=node.id,
                kind=node.kind,
                summary=node.label,
                relevance_score=min(1.0, weight),
                recency_score=recency,
                data=dict(current_version.data),
            )
            entries.append(entry)

        entries.sort(key=lambda e: e.relevance_score, reverse=True)
        return entries

    # ------------------------------------------------------------------
    # Summarization & decay
    # ------------------------------------------------------------------

    def summarize(self) -> str:
        """Return a text summary of the current working memory state.

        Includes context stack contents, attention counts, and top attended nodes.
        """
        lines: list[str] = []
        lines.append(f"Working Memory (capacity={self._capacity})")
        lines.append(f"  Context stack depth: {len(self._context_stack)}")
        if self._context_stack:
            lines.append(f"  Current context: {self._context_stack[-1]}")

        attended = self.get_active_context()
        lines.append(f"  Attended nodes: {len(attended)}")

        for entry in attended[:10]:
            lines.append(
                f"    - [{entry.kind.value}] {entry.summary} "
                f"(relevance={entry.relevance_score:.2f}, "
                f"recency={entry.recency_score:.2f})"
            )

        total_active = len(self._brain.current_graph.active_nodes())
        lines.append(f"  Total active graph nodes: {total_active}")

        return "\n".join(lines)

    def decay(self) -> None:
        """Multiply all attention weights by a 0.95 decay factor.

        Removes entries whose weight drops below a threshold of 0.01 to
        prevent unbounded growth of the attention map.
        """
        to_remove: list[UUID] = []
        for node_id in self._attention_weights:
            self._attention_weights[node_id] *= 0.95
            if self._attention_weights[node_id] < 0.01:
                to_remove.append(node_id)

        for node_id in to_remove:
            del self._attention_weights[node_id]
            self._access_timestamps.pop(node_id, None)


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------

def _tokenize(text: str) -> set[str]:
    """Split text into a set of lowercased word tokens."""
    return set(text.lower().split())


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    """Compute Jaccard similarity between two token sets."""
    if not a and not b:
        return 0.0
    intersection = a & b
    union = a | b
    if not union:
        return 0.0
    return len(intersection) / len(union)
