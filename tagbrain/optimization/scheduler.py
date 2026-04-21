from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Optional
from uuid import UUID, uuid4

from tagbrain.core.edge import EdgeKind
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.mutation import (
    Mutation,
    MutationBatch,
    MutationType,
)
from tagbrain.core.node import NodeKind, NodeStatus
from tagbrain.optimization.divergence import DivergenceEngine, DivergenceScore
from tagbrain.optimization.pathfinder import MutationPlan, PathFinder


class SchedulerStrategy(Enum):
    """Strategy used by :class:`MutationScheduler` to pick the next batch."""

    GREEDY = auto()
    PLANNED = auto()
    EXPLORATORY = auto()
    DEPENDENCY_FIRST = auto()


@dataclass
class SchedulerConfig:
    """Configuration for :class:`MutationScheduler`."""

    strategy: SchedulerStrategy = SchedulerStrategy.PLANNED
    replan_threshold: float = 0.1
    max_mutations_per_step: int = 5
    convergence_threshold: float = 0.01


class MutationScheduler:
    """Orchestrates the application of mutations to converge a graph toward a target.

    Supports four strategies:

    * **GREEDY** -- ask the path-finder for the single best next mutations.
    * **PLANNED** -- generate a full plan up-front and pop batches from it.
    * **EXPLORATORY** -- follow the plan when making progress, but inject
      random mutations when stuck.
    * **DEPENDENCY_FIRST** -- use topological order from the current graph
      to prioritise dependency edges first, then fall back to the plan.
    """

    def __init__(
        self,
        config: Optional[SchedulerConfig] = None,
        divergence_engine: Optional[DivergenceEngine] = None,
        pathfinder: Optional[PathFinder] = None,
    ) -> None:
        self._config = config if config is not None else SchedulerConfig()
        self._divergence = (
            divergence_engine if divergence_engine is not None else DivergenceEngine()
        )
        self._pathfinder = (
            pathfinder if pathfinder is not None else PathFinder()
        )
        self._plan: Optional[MutationPlan] = None
        self._plan_index: int = 0
        self._mutation_history: list[Mutation] = []
        self._score_history: list[DivergenceScore] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def next_step(
        self, current: TemporalGraph, target: TemporalGraph
    ) -> MutationBatch:
        """Return the next batch of mutations to apply based on the active strategy."""
        strategy = self._config.strategy

        if strategy == SchedulerStrategy.GREEDY:
            return self._greedy_step(current, target)
        elif strategy == SchedulerStrategy.PLANNED:
            return self._planned_step(current, target)
        elif strategy == SchedulerStrategy.EXPLORATORY:
            return self._exploratory_step(current, target)
        elif strategy == SchedulerStrategy.DEPENDENCY_FIRST:
            return self._dependency_first_step(current, target)
        else:
            return self._planned_step(current, target)

    def on_mutation_applied(
        self,
        mutation: Mutation,
        current: TemporalGraph,
        target: TemporalGraph,
    ) -> None:
        """Record a mutation and recompute divergence.

        If the divergence has changed by more than the replan threshold
        (and we are using a plan-based strategy) the current plan is
        invalidated so that the next call to :meth:`next_step` re-plans.
        """
        self._mutation_history.append(mutation)
        score = self._divergence.compute(
            current, target, mutation_count=len(self._mutation_history)
        )
        self._score_history.append(score)

        # Check if replanning is needed
        if self._plan is not None and len(self._score_history) >= 2:
            prev = self._score_history[-2].composite
            curr = self._score_history[-1].composite
            # If divergence *increased* by more than the threshold, replan
            if curr - prev > self._config.replan_threshold:
                self._plan = None
                self._plan_index = 0

    def is_converged(self) -> bool:
        """Check if the latest divergence score indicates convergence."""
        if not self._score_history:
            return False
        return self._score_history[-1].is_converged

    def is_stuck(self, window: int = 10) -> bool:
        """Check if no meaningful improvement has occurred over the last *window* scores."""
        if len(self._score_history) < window:
            return False

        recent = self._score_history[-window:]
        first_composite = recent[0].composite
        last_composite = recent[-1].composite

        # Stuck if the improvement over the window is negligible
        improvement = first_composite - last_composite
        return improvement < 0.001

    # ------------------------------------------------------------------
    # Strategy implementations
    # ------------------------------------------------------------------

    def _greedy_step(
        self, current: TemporalGraph, target: TemporalGraph
    ) -> MutationBatch:
        """GREEDY: ask pathfinder for the next best mutations."""
        suggestions = self._pathfinder.suggest_next(
            current, target, self._mutation_history
        )
        limited = suggestions[: self._config.max_mutations_per_step]

        batch = MutationBatch(description="greedy-step")
        for m in limited:
            batch.add(m)
        return batch

    def _planned_step(
        self, current: TemporalGraph, target: TemporalGraph
    ) -> MutationBatch:
        """PLANNED: generate a full plan if needed, then pop the next batch."""
        if self._plan is None or self._plan_index >= len(self._plan.steps):
            self._plan = self._pathfinder.plan(current, target)
            self._plan_index = 0

        if self._plan_index < len(self._plan.steps):
            batch = self._plan.steps[self._plan_index]
            self._plan_index += 1
            return batch

        # Plan is empty -- nothing to do
        return MutationBatch(description="planned-noop")

    def _exploratory_step(
        self, current: TemporalGraph, target: TemporalGraph
    ) -> MutationBatch:
        """EXPLORATORY: follow the plan when making progress, inject randomness when stuck."""
        if self.is_stuck():
            return self._random_exploration_batch(current, target)

        return self._planned_step(current, target)

    def _dependency_first_step(
        self, current: TemporalGraph, target: TemporalGraph
    ) -> MutationBatch:
        """DEPENDENCY_FIRST: prioritise mutations that establish dependency edges."""
        diff = current.diff(target)

        # Look for edges in the target that are dependency-typed and missing
        dep_edge_mutations: list[Mutation] = []
        now = datetime.now(timezone.utc)

        for edge_id in diff.added_edges:
            target_edge = target.get_edge(edge_id)
            if target_edge is not None and target_edge.kind == EdgeKind.DEPENDENCY:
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
                dep_edge_mutations.append(
                    Mutation(
                        id=uuid4(),
                        type=MutationType.ADD_EDGE,
                        timestamp=now,
                        target_id=edge_id,
                        before_state=None,
                        after_state=after_state,
                    )
                )

        if dep_edge_mutations:
            batch = MutationBatch(description="dependency-first-step")
            for m in dep_edge_mutations[: self._config.max_mutations_per_step]:
                batch.add(m)
            return batch

        # No dependency edges to add -- fall back to the plan
        return self._planned_step(current, target)

    def _random_exploration_batch(
        self, current: TemporalGraph, target: TemporalGraph
    ) -> MutationBatch:
        """Generate a batch of random exploratory mutations.

        Picks a random subset of the diff's mutations and shuffles them,
        hoping to escape a local optimum.
        """
        diff = current.diff(target)
        all_mutations = diff.to_mutations()

        if not all_mutations:
            return MutationBatch(description="exploration-noop")

        # Shuffle and pick a subset
        shuffled = list(all_mutations)
        random.shuffle(shuffled)
        selected = shuffled[: self._config.max_mutations_per_step]

        batch = MutationBatch(description="exploration-step")
        for m in selected:
            batch.add(m)
        return batch
