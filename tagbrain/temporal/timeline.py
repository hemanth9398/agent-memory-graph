from __future__ import annotations

from datetime import datetime
from typing import Callable, Optional
from uuid import UUID

from tagbrain.core.edge import EdgeKind, EdgeWeight
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.mutation import Mutation, MutationType
from tagbrain.core.node import NodeKind, NodeStatus


class Timeline:
    """An ordered sequence of :class:`Mutation` entries supporting replay,
    rollback, branching, and filtered queries.
    """

    def __init__(self) -> None:
        self._entries: list[Mutation] = []

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def append(self, mutation: Mutation) -> int:
        """Append a mutation to the timeline and return its index."""
        self._entries.append(mutation)
        return len(self._entries) - 1

    def replay(
        self,
        graph: TemporalGraph,
        from_index: int = 0,
        to_index: Optional[int] = None,
        filter_fn: Optional[Callable[[Mutation], bool]] = None,
    ) -> TemporalGraph:
        """Replay mutations onto *graph* and return it.

        Iterates through the slice ``[from_index : to_index]`` and applies each
        mutation by calling the appropriate graph method.  An optional
        *filter_fn* can be supplied to skip mutations that do not match.
        """
        end = to_index if to_index is not None else len(self._entries)
        for mutation in self._entries[from_index:end]:
            if filter_fn is not None and not filter_fn(mutation):
                continue
            _apply_mutation(graph, mutation)
        return graph

    def rollback_to(self, graph: TemporalGraph, index: int) -> list[Mutation]:
        """Produce the inverse mutations needed to undo from the current end back to *index*.

        Returns the list of inverse mutations in reverse chronological order
        (most recent first).  The mutations are **not** applied -- the caller
        decides when and how to apply them.
        """
        if index < 0:
            index = 0
        if index >= len(self._entries):
            return []

        inverse_mutations: list[Mutation] = []
        for mutation in reversed(self._entries[index:]):
            if mutation.type == MutationType.BATCH:
                # BATCH cannot be directly inverted; skip it
                continue
            inverse_mutations.append(mutation.inverse())
        return inverse_mutations

    def branch(self, name: str, at_index: Optional[int] = None) -> Timeline:
        """Create a new :class:`Timeline` containing entries up to *at_index*.

        If *at_index* is ``None``, all entries are included.  The *name*
        parameter is stored as metadata but the returned object is a plain
        ``Timeline``.
        """
        new_timeline = Timeline()
        end = at_index if at_index is not None else len(self._entries)
        for mutation in self._entries[:end]:
            new_timeline.append(mutation)
        return new_timeline

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def entries_between(self, start: datetime, end: datetime) -> list[Mutation]:
        """Return all mutations whose timestamp falls in ``[start, end]``."""
        return [
            m for m in self._entries
            if start <= m.timestamp <= end
        ]

    def entries_by_source(self, source: str) -> list[Mutation]:
        """Return all mutations whose ``source`` field matches *source*."""
        return [m for m in self._entries if m.source == source]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def length(self) -> int:
        """Total number of entries in the timeline."""
        return len(self._entries)

    @property
    def latest_timestamp(self) -> Optional[datetime]:
        """Timestamp of the most recent entry, or ``None`` if empty."""
        if not self._entries:
            return None
        return self._entries[-1].timestamp


# ------------------------------------------------------------------
# Internal helper
# ------------------------------------------------------------------

def _apply_mutation(graph: TemporalGraph, mutation: Mutation) -> None:
    """Dispatch a single mutation to the appropriate graph method."""
    after = mutation.after_state or {}

    if mutation.type == MutationType.ADD_NODE:
        kind = NodeKind(after.get("kind", "artifact"))
        label = after.get("label", "")
        data = after.get("data", {})
        status_val = after.get("status")
        status = NodeStatus(status_val) if status_val else NodeStatus.PENDING
        tags_raw = after.get("tags")
        tags = set(tags_raw) if tags_raw else None
        meta = after.get("metadata")
        graph.add_node(
            kind=kind,
            label=label,
            data=data,
            status=status,
            tags=tags,
            metadata=meta,
        )

    elif mutation.type == MutationType.EVOLVE_NODE:
        data = after.get("data", {})
        status_val = after.get("status")
        status = NodeStatus(status_val) if status_val else None
        meta = after.get("metadata")
        graph.evolve_node(
            node_id=mutation.target_id,
            data=data,
            status=status,
            metadata=meta,
        )

    elif mutation.type == MutationType.REMOVE_NODE:
        graph.remove_node(mutation.target_id)

    elif mutation.type == MutationType.ADD_EDGE:
        source_id = (
            UUID(after["source_id"])
            if isinstance(after.get("source_id"), str)
            else after.get("source_id", mutation.target_id)
        )
        target_id = (
            UUID(after["target_id"])
            if isinstance(after.get("target_id"), str)
            else after.get("target_id", mutation.target_id)
        )
        kind = EdgeKind(after.get("kind", "causal"))
        weight_raw = after.get("weight")
        weight = EdgeWeight(**weight_raw) if weight_raw else None
        meta = after.get("metadata")
        graph.add_edge(
            source_id=source_id,
            target_id=target_id,
            kind=kind,
            weight=weight,
            metadata=meta,
        )

    elif mutation.type == MutationType.REMOVE_EDGE:
        graph.remove_edge(mutation.target_id)

    # REWEIGHT_EDGE and BATCH are not replayed as standalone operations here;
    # callers needing those should use graph.apply_batch() directly.
