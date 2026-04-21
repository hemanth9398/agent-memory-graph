from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from tagbrain.core.graph import TemporalGraph
from tagbrain.core.mutation import Mutation, MutationBatch, MutationType
from tagbrain.targets.target_graph import TargetMode


@dataclass
class EvolutionConstraints:
    """Bounds that govern how far an evolving target may drift."""

    max_drift: float = 0.3
    max_node_additions: int = 50
    max_node_removals: int = 10
    require_approval: bool = False


class EvolvingTarget(TargetMode):
    """A mutable target graph that tracks refinement history and enforces constraints."""

    def __init__(
        self,
        initial_target: TemporalGraph,
        constraints: Optional[EvolutionConstraints] = None,
    ) -> None:
        self._original = initial_target  # Keep original for drift measurement
        # Deep-copy so mutations to _current_target never touch _original
        self._current_target = copy.deepcopy(initial_target)
        self._constraints = constraints or EvolutionConstraints()
        self._refinement_history: list[tuple[datetime, str, list[Mutation]]] = []

    # ------------------------------------------------------------------
    # TargetMode interface
    # ------------------------------------------------------------------

    def get_target(self) -> TemporalGraph:
        return self._current_target

    def is_mutable(self) -> bool:
        return True

    def divergence_from_original(self) -> float:
        """Normalised edit-distance between original and current target.

        Uses ``TemporalGraph.diff`` to count structural changes, then
        divides by the total number of elements (nodes + edges) in the
        original graph so the result sits in roughly [0, 1].
        """
        gd = self._original.diff(self._current_target)
        total_original = self._original.node_count + self._original.edge_count
        if total_original == 0:
            return 0.0
        return min(gd.edit_distance / total_original, 1.0)

    # ------------------------------------------------------------------
    # Refinement
    # ------------------------------------------------------------------

    def can_refine(self, mutations: list[Mutation]) -> tuple[bool, str]:
        """Check whether *mutations* can be applied within constraints.

        Returns ``(True, "")`` when allowed, or ``(False, reason)`` when not.
        """
        if self._constraints.require_approval:
            return False, "Constraint require_approval is True; manual approval needed"

        # Count additions / removals in the proposed mutations
        additions = sum(1 for m in mutations if m.type == MutationType.ADD_NODE)
        removals = sum(1 for m in mutations if m.type == MutationType.REMOVE_NODE)

        # Accumulate totals across all previous refinements
        past_additions = sum(
            sum(1 for m in muts if m.type == MutationType.ADD_NODE)
            for _, _, muts in self._refinement_history
        )
        past_removals = sum(
            sum(1 for m in muts if m.type == MutationType.REMOVE_NODE)
            for _, _, muts in self._refinement_history
        )

        if past_additions + additions > self._constraints.max_node_additions:
            return (
                False,
                f"Node additions would exceed limit "
                f"({past_additions + additions} > {self._constraints.max_node_additions})",
            )

        if past_removals + removals > self._constraints.max_node_removals:
            return (
                False,
                f"Node removals would exceed limit "
                f"({past_removals + removals} > {self._constraints.max_node_removals})",
            )

        # Simulate drift: apply mutations to a throwaway copy and measure
        trial = copy.deepcopy(self._current_target)
        batch = MutationBatch(description="drift_check")
        for m in mutations:
            batch.add(m)
        try:
            trial.apply_batch(batch)
        except (KeyError, ValueError) as exc:
            return False, f"Mutation application failed: {exc}"

        total_original = self._original.node_count + self._original.edge_count
        if total_original > 0:
            gd = self._original.diff(trial)
            projected_drift = min(gd.edit_distance / total_original, 1.0)
        else:
            projected_drift = 0.0

        if projected_drift > self._constraints.max_drift:
            return (
                False,
                f"Drift would exceed max_drift "
                f"({projected_drift:.4f} > {self._constraints.max_drift})",
            )

        return True, ""

    def refine(self, mutations: list[Mutation], reason: str = "") -> bool:
        """Apply *mutations* to the current target if constraints allow.

        Returns ``True`` if the refinement was applied, ``False`` if rejected.
        """
        ok, _ = self.can_refine(mutations)
        if not ok:
            return False

        batch = MutationBatch(description=reason or "refinement")
        for m in mutations:
            batch.add(m)
        self._current_target.apply_batch(batch)

        self._refinement_history.append(
            (datetime.now(timezone.utc), reason, list(mutations))
        )
        return True

    def rollback_refinement(self, to_index: int) -> None:
        """Restore *_current_target* from *_original* and replay refinements up to *to_index*.

        After this call ``refinement_count == to_index``.
        """
        if to_index < 0 or to_index > len(self._refinement_history):
            raise IndexError(
                f"to_index {to_index} out of range "
                f"[0, {len(self._refinement_history)}]"
            )

        # Reset to a fresh deep-copy of the original
        self._current_target = copy.deepcopy(self._original)

        # Replay refinements [0, to_index)
        kept: list[tuple[datetime, str, list[Mutation]]] = []
        for ts, reason, mutations in self._refinement_history[:to_index]:
            batch = MutationBatch(description=reason or "replay")
            for m in mutations:
                batch.add(m)
            self._current_target.apply_batch(batch)
            kept.append((ts, reason, mutations))

        self._refinement_history = kept

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def refinement_count(self) -> int:
        return len(self._refinement_history)

    @property
    def remaining_drift_budget(self) -> float:
        """How much drift headroom is left before hitting max_drift."""
        current_drift = self.divergence_from_original()
        remaining = self._constraints.max_drift - current_drift
        return max(remaining, 0.0)
