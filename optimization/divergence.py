from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
from uuid import UUID

from tagbrain.core.graph import TemporalGraph
from tagbrain.optimization.semantic import SemanticDivergence
from tagbrain.optimization.structural import StructuralDivergence


@dataclass
class DivergenceWeights:
    """Relative weights for compositing divergence components."""

    structural: float = 0.4
    semantic: float = 0.35
    path_efficiency: float = 0.25


@dataclass
class DivergenceScore:
    """A composite divergence measurement between two graph states."""

    structural: float = 0.0
    semantic: float = 0.0
    path_efficiency: float = 0.0
    composite: float = 0.0
    missing_nodes: int = 0
    extra_nodes: int = 0
    mismatched_nodes: int = 0
    missing_edges: int = 0
    extra_edges: int = 0

    @property
    def is_converged(self) -> bool:
        """Return ``True`` when the composite score is near zero."""
        return self.composite < 0.01


class DivergenceEngine:
    """Orchestrates structural and semantic divergence into a single composite score.

    The composite score is a weighted sum of:
    - **structural**: normalised edit distance between graph topologies.
    - **semantic**: average embedding distance across aligned node pairs.
    - **path_efficiency**: how efficiently mutations have been applied
      relative to the optimal number required.
    """

    def __init__(
        self,
        weights: Optional[DivergenceWeights] = None,
    ) -> None:
        self._weights = weights if weights is not None else DivergenceWeights()
        self._structural = StructuralDivergence()
        self._semantic = SemanticDivergence()

    def compute(
        self,
        current: TemporalGraph,
        target: TemporalGraph,
        mutation_count: int = 0,
    ) -> DivergenceScore:
        """Compute a full divergence score between *current* and *target*.

        Parameters
        ----------
        current:
            The graph in its present state.
        target:
            The desired graph state.
        mutation_count:
            Number of mutations that have been applied so far.  Used to
            compute path efficiency.
        """
        # 1. Structural score
        structural_score = self._structural.compute(current, target)

        # 2. Node alignment (used by semantic scorer)
        alignment = self._structural.node_alignment(current, target)

        # 3. Semantic score
        semantic_score = self._semantic.compute(current, target, alignment)

        # 4. Path efficiency
        diff = current.diff(target)
        optimal_mutations = diff.edit_distance
        if mutation_count > 0 and optimal_mutations > 0:
            # Ratio of optimal to actual -- 1.0 means perfectly efficient,
            # lower means wasteful.  We want divergence, so invert.
            efficiency = min(1.0, optimal_mutations / mutation_count)
            path_efficiency_score = 1.0 - efficiency
        elif mutation_count > 0 and optimal_mutations == 0:
            # All needed changes done but mutations were applied -- fully converged
            path_efficiency_score = 0.0
        else:
            # No mutations applied yet -- path efficiency is neutral
            path_efficiency_score = 0.0

        # 5. Weighted composite
        w = self._weights
        composite = (
            w.structural * structural_score
            + w.semantic * semantic_score
            + w.path_efficiency * path_efficiency_score
        )

        # Gather detail counts from the diff
        missing_nodes = len(diff.added_nodes)     # in target but not current
        extra_nodes = len(diff.removed_nodes)      # in current but not target
        mismatched_nodes = len(diff.modified_nodes)
        missing_edges = len(diff.added_edges)
        extra_edges = len(diff.removed_edges)

        return DivergenceScore(
            structural=structural_score,
            semantic=semantic_score,
            path_efficiency=path_efficiency_score,
            composite=min(1.0, composite),
            missing_nodes=missing_nodes,
            extra_nodes=extra_nodes,
            mismatched_nodes=mismatched_nodes,
            missing_edges=missing_edges,
            extra_edges=extra_edges,
        )

    def convergence_rate(self, scores: list[DivergenceScore]) -> float:
        """Compute the convergence rate from a history of scores.

        A positive return value means the system is converging (composite
        scores are decreasing).  A negative value means it is diverging.
        Zero means no history or no measurable change.

        The rate is computed as the difference between the average of the
        older half and the average of the newer half of the composite
        scores.
        """
        if len(scores) < 2:
            return 0.0

        composites = [s.composite for s in scores]
        midpoint = len(composites) // 2

        older_half = composites[:midpoint]
        newer_half = composites[midpoint:]

        older_avg = sum(older_half) / len(older_half)
        newer_avg = sum(newer_half) / len(newer_half)

        # Positive means improvement (older was higher, newer is lower)
        return older_avg - newer_avg
