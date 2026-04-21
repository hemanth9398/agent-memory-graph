from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from uuid import UUID, uuid4


class MutationType(Enum):
    ADD_NODE = "add_node"
    EVOLVE_NODE = "evolve_node"
    REMOVE_NODE = "remove_node"
    ADD_EDGE = "add_edge"
    REWEIGHT_EDGE = "reweight_edge"
    REMOVE_EDGE = "remove_edge"
    BATCH = "batch"


_INVERSE_TYPE_MAP: dict[MutationType, MutationType] = {
    MutationType.ADD_NODE: MutationType.REMOVE_NODE,
    MutationType.REMOVE_NODE: MutationType.ADD_NODE,
    MutationType.EVOLVE_NODE: MutationType.EVOLVE_NODE,
    MutationType.ADD_EDGE: MutationType.REMOVE_EDGE,
    MutationType.REMOVE_EDGE: MutationType.ADD_EDGE,
    MutationType.REWEIGHT_EDGE: MutationType.REWEIGHT_EDGE,
}


@dataclass(frozen=True)
class Mutation:
    """A single, immutable record of a graph mutation for temporal replay."""

    id: UUID
    type: MutationType
    timestamp: datetime
    target_id: UUID
    before_state: Optional[dict] = None
    after_state: Optional[dict] = None
    source: str = ""
    metadata: dict = field(default_factory=dict)

    def inverse(self) -> Mutation:
        """Produce the inverse mutation that undoes this one.

        The inverse swaps ``before_state`` and ``after_state`` and maps the
        mutation type to its logical opposite:

        * ADD_NODE  <-> REMOVE_NODE
        * ADD_EDGE  <-> REMOVE_EDGE
        * EVOLVE_NODE   -> EVOLVE_NODE  (states swapped)
        * REWEIGHT_EDGE -> REWEIGHT_EDGE (states swapped)

        The ``BATCH`` type has no single inverse and will raise a
        ``ValueError``.
        """
        if self.type == MutationType.BATCH:
            raise ValueError(
                "Cannot invert a BATCH mutation directly; "
                "use MutationBatch.rollback_plan() instead."
            )

        inverse_type = _INVERSE_TYPE_MAP[self.type]

        return Mutation(
            id=uuid4(),
            type=inverse_type,
            timestamp=datetime.now(timezone.utc),
            target_id=self.target_id,
            before_state=self.after_state,
            after_state=self.before_state,
            source=self.source,
            metadata=self.metadata,
        )


@dataclass
class MutationBatch:
    """An ordered group of mutations that should be applied (or rolled back) together."""

    id: UUID = field(default_factory=uuid4)
    mutations: list[Mutation] = field(default_factory=list)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    description: str = ""

    def add(self, mutation: Mutation) -> None:
        """Append *mutation* to the batch."""
        self.mutations.append(mutation)

    def rollback_plan(self) -> list[Mutation]:
        """Return the list of inverse mutations in reverse application order.

        This gives a plan that, when applied sequentially, undoes every
        mutation in the batch from newest to oldest.
        """
        return [m.inverse() for m in reversed(self.mutations)]


@dataclass
class GraphDiff:
    """A structural diff between two graph snapshots.

    Each field captures one category of change so that callers can inspect
    the diff at a glance or convert it into a replayable mutation sequence
    via :meth:`to_mutations`.
    """

    added_nodes: list[UUID] = field(default_factory=list)
    removed_nodes: list[UUID] = field(default_factory=list)
    modified_nodes: list[tuple[UUID, dict, dict]] = field(default_factory=list)
    added_edges: list[UUID] = field(default_factory=list)
    removed_edges: list[UUID] = field(default_factory=list)
    modified_edges: list[tuple[UUID, dict, dict]] = field(default_factory=list)

    @property
    def edit_distance(self) -> int:
        """Total count of all individual changes in the diff."""
        return (
            len(self.added_nodes)
            + len(self.removed_nodes)
            + len(self.modified_nodes)
            + len(self.added_edges)
            + len(self.removed_edges)
            + len(self.modified_edges)
        )

    def to_mutations(self) -> list[Mutation]:
        """Convert this diff into an ordered sequence of :class:`Mutation` objects.

        The ordering is deterministic:

        1. Node additions
        2. Node modifications (evolve)
        3. Node removals
        4. Edge additions
        5. Edge modifications (reweight)
        6. Edge removals

        This ensures that nodes exist before edges reference them and that
        edges are removed before the nodes they connect.
        """
        now = datetime.now(timezone.utc)
        mutations: list[Mutation] = []

        for node_id in self.added_nodes:
            mutations.append(
                Mutation(
                    id=uuid4(),
                    type=MutationType.ADD_NODE,
                    timestamp=now,
                    target_id=node_id,
                    before_state=None,
                    after_state=None,
                )
            )

        for node_id, before, after in self.modified_nodes:
            mutations.append(
                Mutation(
                    id=uuid4(),
                    type=MutationType.EVOLVE_NODE,
                    timestamp=now,
                    target_id=node_id,
                    before_state=before,
                    after_state=after,
                )
            )

        for node_id in self.removed_nodes:
            mutations.append(
                Mutation(
                    id=uuid4(),
                    type=MutationType.REMOVE_NODE,
                    timestamp=now,
                    target_id=node_id,
                    before_state=None,
                    after_state=None,
                )
            )

        for edge_id in self.added_edges:
            mutations.append(
                Mutation(
                    id=uuid4(),
                    type=MutationType.ADD_EDGE,
                    timestamp=now,
                    target_id=edge_id,
                    before_state=None,
                    after_state=None,
                )
            )

        for edge_id, before, after in self.modified_edges:
            mutations.append(
                Mutation(
                    id=uuid4(),
                    type=MutationType.REWEIGHT_EDGE,
                    timestamp=now,
                    target_id=edge_id,
                    before_state=before,
                    after_state=after,
                )
            )

        for edge_id in self.removed_edges:
            mutations.append(
                Mutation(
                    id=uuid4(),
                    type=MutationType.REMOVE_EDGE,
                    timestamp=now,
                    target_id=edge_id,
                    before_state=None,
                    after_state=None,
                )
            )

        return mutations
