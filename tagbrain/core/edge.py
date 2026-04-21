from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import UUID, uuid4


class EdgeKind(Enum):
    CAUSAL = "causal"
    TEMPORAL = "temporal"
    DEPENDENCY = "dependency"
    SIMILARITY = "similarity"
    CONTAINS = "contains"
    CONFLICTS = "conflicts"
    REFINES = "refines"
    BLOCKS = "blocks"


@dataclass(frozen=True)
class EdgeWeight:
    """Composite weight attached to an edge.

    Every component is clamped to the [0, 1] range on creation.
    """

    structural: float = 1.0
    semantic: float = 0.0
    temporal: float = 0.0
    confidence: float = 1.0

    def __post_init__(self) -> None:
        # frozen=True requires object.__setattr__ for validation
        for fname in ("structural", "semantic", "temporal", "confidence"):
            value = getattr(self, fname)
            if not isinstance(value, (int, float)):
                raise TypeError(f"{fname} must be a float, got {type(value).__name__}")
            object.__setattr__(self, fname, max(0.0, min(1.0, float(value))))


@dataclass
class Edge:
    """A directed, typed edge in the temporal knowledge graph.

    Edges connect two nodes (``source_id`` -> ``target_id``), carry a
    composite weight, and support temporal expiration so that historical
    relationships are preserved without polluting active queries.
    """

    source_id: UUID
    target_id: UUID
    kind: EdgeKind
    id: UUID = field(default_factory=uuid4)
    weight: EdgeWeight = field(default_factory=EdgeWeight)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    expired_at: Optional[datetime] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        """Return ``True`` if this edge has not been expired."""
        return self.expired_at is None

    def expire(self, timestamp: Optional[datetime] = None) -> None:
        """Mark the edge as expired.

        If *timestamp* is not provided it defaults to the current UTC time.
        """
        self.expired_at = timestamp if timestamp is not None else datetime.now(timezone.utc)

    def reweight(self, weight: EdgeWeight) -> None:
        """Replace the current weight with a new ``EdgeWeight``."""
        self.weight = weight
