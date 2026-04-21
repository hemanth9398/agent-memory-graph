from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class HybridTimestamp:
    """A hybrid logical clock timestamp combining wall-clock time with a logical counter.

    Comparison is lexicographic: wall_time first, then logical.
    """

    wall_time: datetime
    logical: int = 0

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, HybridTimestamp):
            return NotImplemented
        if self.wall_time != other.wall_time:
            return self.wall_time < other.wall_time
        return self.logical < other.logical

    def __le__(self, other: object) -> bool:
        if not isinstance(other, HybridTimestamp):
            return NotImplemented
        return self == other or self < other

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HybridTimestamp):
            return NotImplemented
        return self.wall_time == other.wall_time and self.logical == other.logical

    def __hash__(self) -> int:
        return hash((self.wall_time, self.logical))


class TemporalClock:
    """Maintains a monotonically increasing hybrid timestamp.

    Each call to :meth:`now` is guaranteed to return a unique timestamp that is
    strictly greater than all previously issued timestamps.  If the physical
    wall-clock has not advanced since the last call, the logical component is
    incremented instead.
    """

    def __init__(self) -> None:
        self._last: HybridTimestamp | None = None

    def now(self) -> HybridTimestamp:
        """Return a guaranteed-unique, monotonically increasing timestamp."""
        current_wall = datetime.now(timezone.utc)

        if self._last is None:
            ts = HybridTimestamp(wall_time=current_wall, logical=0)
        elif current_wall > self._last.wall_time:
            ts = HybridTimestamp(wall_time=current_wall, logical=0)
        else:
            # Wall time has not advanced; increment logical counter
            ts = HybridTimestamp(
                wall_time=self._last.wall_time,
                logical=self._last.logical + 1,
            )

        self._last = ts
        return ts

    def advance_to(self, observed: HybridTimestamp) -> HybridTimestamp:
        """Advance the clock to at least the *observed* timestamp.

        If the observed timestamp is ahead of our current state, we adopt it
        (with an incremented logical counter to ensure uniqueness).  Otherwise
        we simply return the next :meth:`now` value.
        """
        current_wall = datetime.now(timezone.utc)

        if self._last is None:
            # No prior state -- start from the max of observed and current wall
            if observed.wall_time > current_wall:
                ts = HybridTimestamp(
                    wall_time=observed.wall_time,
                    logical=observed.logical + 1,
                )
            else:
                ts = HybridTimestamp(wall_time=current_wall, logical=0)
        else:
            # Determine the maximum wall time among all three sources
            max_wall = max(current_wall, self._last.wall_time, observed.wall_time)

            if max_wall == current_wall and current_wall > self._last.wall_time and current_wall > observed.wall_time:
                # Physical clock is strictly ahead
                ts = HybridTimestamp(wall_time=current_wall, logical=0)
            elif max_wall == self._last.wall_time and self._last.wall_time == observed.wall_time:
                # All at the same wall time -- take the max logical + 1
                ts = HybridTimestamp(
                    wall_time=max_wall,
                    logical=max(self._last.logical, observed.logical) + 1,
                )
            elif max_wall == observed.wall_time and observed.wall_time > self._last.wall_time:
                # Observed is ahead of our last
                if observed.wall_time > current_wall:
                    ts = HybridTimestamp(
                        wall_time=observed.wall_time,
                        logical=observed.logical + 1,
                    )
                else:
                    # current_wall == observed.wall_time (or current is ahead handled above)
                    ts = HybridTimestamp(
                        wall_time=max(current_wall, observed.wall_time),
                        logical=observed.logical + 1 if max(current_wall, observed.wall_time) == observed.wall_time else 0,
                    )
            else:
                # self._last.wall_time is the max and > observed.wall_time
                if self._last.wall_time == current_wall:
                    ts = HybridTimestamp(
                        wall_time=self._last.wall_time,
                        logical=self._last.logical + 1,
                    )
                elif self._last.wall_time > current_wall:
                    ts = HybridTimestamp(
                        wall_time=self._last.wall_time,
                        logical=self._last.logical + 1,
                    )
                else:
                    ts = HybridTimestamp(wall_time=current_wall, logical=0)

        self._last = ts
        return ts
