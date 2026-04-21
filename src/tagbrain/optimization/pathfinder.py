from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from uuid import UUID, uuid4

from tagbrain.core.edge import EdgeKind, EdgeWeight
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.mutation import (
    GraphDiff,
    Mutation,
    MutationBatch,
    MutationType,
)
from tagbrain.core.node import NodeKind, NodeStatus
from tagbrain.optimization.structural import StructuralDivergence


@dataclass
class MutationPlan:
    """An ordered sequence of mutation batches that transforms one graph toward another."""

    steps: list[MutationBatch] = field(default_factory=list)
    estimated_cost: float = 0.0
    estimated_divergence_after: float = 0.0
    confidence: float = 0.0

    @property
    def total_mutations(self) -> int:
        """Total number of individual mutations across all batches."""
        return sum(len(batch.mutations) for batch in self.steps)


@dataclass
class PlanConstraints:
    """Constraints that limit or guide the mutation planning process."""

    max_mutations: int = 100
    max_time_seconds: float = 5.0
    forbidden_mutation_types: list[str] = field(default_factory=list)
    priority_node_ids: list[UUID] = field(default_factory=list)


class PathFinder:
    """Plans a sequence of mutations to transform one graph toward another.

    Uses the structural diff to determine what changes are needed, converts
    those into concrete mutations, orders them by dependency, and groups
    them into batches.
    """

    def __init__(self, max_depth: int = 50, beam_width: int = 5) -> None:
        self._max_depth = max_depth
        self._beam_width = beam_width
        self._structural = StructuralDivergence()

    def plan(
        self,
        current: TemporalGraph,
        target: TemporalGraph,
        constraints: Optional[PlanConstraints] = None,
    ) -> MutationPlan:
        """Generate a mutation plan from *current* to *target*.

        Steps:
        1. Compute the structural diff to find what needs to change.
        2. Convert the diff into concrete mutations using
           :meth:`GraphDiff.to_mutations`.
        3. Filter by constraints (forbidden types, max mutations).
        4. Re-order with dependency awareness (node adds before edge adds,
           edge removes before node removes).
        5. Group into batches.
        """
        if constraints is None:
            constraints = PlanConstraints()

        diff: GraphDiff = current.diff(target)
        raw_mutations = self._diff_to_concrete_mutations(current, target, diff)

        # Filter forbidden mutation types
        forbidden = set(constraints.forbidden_mutation_types)
        filtered: list[Mutation] = [
            m for m in raw_mutations if m.type.value not in forbidden
        ]

        # Prioritise mutations that touch priority nodes
        priority_set = set(constraints.priority_node_ids)
        if priority_set:
            priority_mutations: list[Mutation] = []
            rest: list[Mutation] = []
            for m in filtered:
                if m.target_id in priority_set:
                    priority_mutations.append(m)
                else:
                    rest.append(m)
            filtered = priority_mutations + rest

        # Enforce max_mutations cap
        if len(filtered) > constraints.max_mutations:
            filtered = filtered[: constraints.max_mutations]

        # Order by dependency: ADD_NODE first, then EVOLVE, then edges, then removals
        ordered = self._dependency_order(filtered)

        # Group into batches
        batches = self._group_into_batches(ordered)

        total_cost = sum(
            self._mutation_cost(m) for batch in batches for m in batch.mutations
        )

        # Estimate remaining divergence after applying all planned mutations
        planned_edit_distance = diff.edit_distance
        planned_reduction = len(filtered)
        remaining = max(0, planned_edit_distance - planned_reduction)

        # Total elements for normalisation
        current_node_keys = {(n.label, n.kind) for n in current._nodes.values()}
        target_node_keys = {(n.label, n.kind) for n in target._nodes.values()}
        current_edge_keys = {
            (e.source_id, e.target_id, e.kind) for e in current._edges.values()
        }
        target_edge_keys = {
            (e.source_id, e.target_id, e.kind) for e in target._edges.values()
        }
        total_elements = len(current_node_keys | target_node_keys) + len(
            current_edge_keys | target_edge_keys
        )

        estimated_div = remaining / total_elements if total_elements > 0 else 0.0

        # Confidence: higher when we can address more of the diff
        confidence = (
            planned_reduction / planned_edit_distance
            if planned_edit_distance > 0
            else 1.0
        )

        return MutationPlan(
            steps=batches,
            estimated_cost=total_cost,
            estimated_divergence_after=min(1.0, estimated_div),
            confidence=min(1.0, confidence),
        )

    def suggest_next(
        self,
        current: TemporalGraph,
        target: TemporalGraph,
        history: list[Mutation],
    ) -> list[Mutation]:
        """Greedily suggest the next mutations that reduce the diff the most.

        Returns up to ``beam_width`` mutations, preferring those that address
        the largest categories of difference first (node additions/removals
        before edge changes).
        """
        diff: GraphDiff = current.diff(target)
        concrete = self._diff_to_concrete_mutations(current, target, diff)

        # Exclude mutations whose target_id was already addressed in history
        addressed_ids: set[UUID] = {m.target_id for m in history}
        remaining = [m for m in concrete if m.target_id not in addressed_ids]

        # Score each mutation: node mutations are worth more than edge mutations
        def score(m: Mutation) -> float:
            if m.type in (MutationType.ADD_NODE, MutationType.REMOVE_NODE):
                return 2.0
            if m.type == MutationType.EVOLVE_NODE:
                return 1.5
            return 1.0

        remaining.sort(key=score, reverse=True)
        return remaining[: self._beam_width]

    def estimate_remaining_cost(
        self, current: TemporalGraph, target: TemporalGraph
    ) -> float:
        """Use graph diff edit_distance as a cost estimate."""
        diff = current.diff(target)
        return float(diff.edit_distance)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _diff_to_concrete_mutations(
        self,
        current: TemporalGraph,
        target: TemporalGraph,
        diff: GraphDiff,
    ) -> list[Mutation]:
        """Convert a diff into concrete mutations with proper state payloads."""
        now = datetime.now(timezone.utc)
        mutations: list[Mutation] = []

        # Node additions -- pull state from target graph
        for node_id in diff.added_nodes:
            target_node = target.get_node(node_id)
            after_state = None
            if target_node is not None:
                current_version = target_node.current
                after_state = {
                    "kind": target_node.kind.value,
                    "label": target_node.label,
                    "data": dict(current_version.data) if current_version else {},
                    "status": current_version.status.value if current_version else "pending",
                    "tags": sorted(target_node.tags),
                    "metadata": dict(current_version.metadata) if current_version else {},
                }
            mutations.append(
                Mutation(
                    id=uuid4(),
                    type=MutationType.ADD_NODE,
                    timestamp=now,
                    target_id=node_id,
                    before_state=None,
                    after_state=after_state,
                )
            )

        # Node modifications
        for node_id, before_state, after_state in diff.modified_nodes:
            mutations.append(
                Mutation(
                    id=uuid4(),
                    type=MutationType.EVOLVE_NODE,
                    timestamp=now,
                    target_id=node_id,
                    before_state=before_state,
                    after_state=after_state,
                )
            )

        # Node removals
        for node_id in diff.removed_nodes:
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

        # Edge additions -- pull state from target graph
        for edge_id in diff.added_edges:
            target_edge = target.get_edge(edge_id)
            after_state = None
            if target_edge is not None:
                after_state = {
                    "source_id": str(target_edge.source_id),
                    "target_id": str(target_edge.target_id),
                    "kind": target_edge.kind.value,
                    "weight": {
                        "structural": target_edge.weight.structural,
                        "semantic": target_edge.weight.semantic,
                        "temporal": target_edge.weight.temporal,
                        "confidence": target_edge.weight.confidence,
                    },
                    "metadata": dict(target_edge.metadata),
                }
            mutations.append(
                Mutation(
                    id=uuid4(),
                    type=MutationType.ADD_EDGE,
                    timestamp=now,
                    target_id=edge_id,
                    before_state=None,
                    after_state=after_state,
                )
            )

        # Edge modifications (reweight)
        for edge_id, before_state, after_state in diff.modified_edges:
            mutations.append(
                Mutation(
                    id=uuid4(),
                    type=MutationType.REWEIGHT_EDGE,
                    timestamp=now,
                    target_id=edge_id,
                    before_state=before_state,
                    after_state=after_state,
                )
            )

        # Edge removals
        for edge_id in diff.removed_edges:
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

    @staticmethod
    def _dependency_order(mutations: list[Mutation]) -> list[Mutation]:
        """Sort mutations so that dependencies are respected.

        Order: ADD_NODE -> EVOLVE_NODE -> ADD_EDGE / REWEIGHT_EDGE
               -> REMOVE_EDGE -> REMOVE_NODE
        """
        type_priority = {
            MutationType.ADD_NODE: 0,
            MutationType.EVOLVE_NODE: 1,
            MutationType.ADD_EDGE: 2,
            MutationType.REWEIGHT_EDGE: 3,
            MutationType.REMOVE_EDGE: 4,
            MutationType.REMOVE_NODE: 5,
        }
        return sorted(
            mutations,
            key=lambda m: type_priority.get(m.type, 99),
        )

    @staticmethod
    def _group_into_batches(
        mutations: list[Mutation], max_per_batch: int = 10
    ) -> list[MutationBatch]:
        """Group an ordered list of mutations into batches of bounded size.

        Adjacent mutations of the same type are grouped together up to
        *max_per_batch* per batch.
        """
        if not mutations:
            return []

        batches: list[MutationBatch] = []
        current_batch = MutationBatch(description=f"batch-{len(batches)}")
        current_type: Optional[MutationType] = None

        for m in mutations:
            # Start a new batch on type change or when at capacity
            if (
                current_type is not None
                and m.type != current_type
            ) or len(current_batch.mutations) >= max_per_batch:
                if current_batch.mutations:
                    batches.append(current_batch)
                current_batch = MutationBatch(description=f"batch-{len(batches)}")

            current_batch.add(m)
            current_type = m.type

        if current_batch.mutations:
            batches.append(current_batch)

        return batches

    @staticmethod
    def _mutation_cost(mutation: Mutation) -> float:
        """Assign a heuristic cost to a single mutation."""
        costs = {
            MutationType.ADD_NODE: 1.0,
            MutationType.EVOLVE_NODE: 0.5,
            MutationType.REMOVE_NODE: 0.8,
            MutationType.ADD_EDGE: 0.6,
            MutationType.REWEIGHT_EDGE: 0.3,
            MutationType.REMOVE_EDGE: 0.4,
        }
        return costs.get(mutation.type, 1.0)
