from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from tagbrain.core.graph import TemporalGraph
from tagbrain.core.node import NodeStatus


class TargetMode(ABC):
    """Abstract interface for a target graph policy."""

    @abstractmethod
    def get_target(self) -> TemporalGraph:
        """Return the current target graph."""
        ...

    @abstractmethod
    def is_mutable(self) -> bool:
        """Return True if the target can be refined after creation."""
        ...

    @abstractmethod
    def divergence_from_original(self) -> float:
        """Return a normalised [0, 1] measure of how far the target has drifted."""
        ...


@dataclass
class TargetMetrics:
    """Aggregate metrics derived from a target graph."""

    total_nodes: int = 0
    completed_nodes: int = 0
    completion_ratio: float = 0.0
    drift_from_original: float = 0.0
    last_refinement: Optional[datetime] = None

    @classmethod
    def from_target(cls, target_mode: TargetMode) -> TargetMetrics:
        """Compute metrics from a *target_mode* instance.

        Counts total active nodes, completed nodes (NodeStatus.COMPLETED),
        derives the completion ratio, and records divergence.
        """
        graph = target_mode.get_target()
        active = graph.active_nodes()
        total = len(active)
        completed = sum(
            1 for n in active if n.status == NodeStatus.COMPLETED
        )
        ratio = completed / total if total > 0 else 0.0
        drift = target_mode.divergence_from_original()

        # Determine the last refinement timestamp from the mutation log.
        last_ref: Optional[datetime] = None
        if graph.mutation_count > 0:
            last_ref = graph._mutation_log[-1].timestamp

        return cls(
            total_nodes=total,
            completed_nodes=completed,
            completion_ratio=ratio,
            drift_from_original=drift,
            last_refinement=last_ref,
        )
