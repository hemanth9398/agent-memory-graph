from __future__ import annotations

from datetime import datetime, timezone

from tagbrain.core.graph import TemporalGraph
from tagbrain.targets.target_graph import TargetMode


class FixedTarget(TargetMode):
    """Frozen reference target -- PPO-like.  Once set, never changes."""

    def __init__(self, target: TemporalGraph) -> None:
        self._target = target
        self._frozen_at = datetime.now(timezone.utc)

    def get_target(self) -> TemporalGraph:
        return self._target

    def is_mutable(self) -> bool:
        return False

    def divergence_from_original(self) -> float:
        return 0.0

    @property
    def frozen_at(self) -> datetime:
        return self._frozen_at
