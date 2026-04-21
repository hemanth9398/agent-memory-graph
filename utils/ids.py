from __future__ import annotations

import uuid
from uuid import UUID

# Fixed namespace for deterministic ID generation
_NAMESPACE = UUID("a3b2c1d0-e5f6-4a7b-8c9d-0e1f2a3b4c5d")


def generate_id() -> UUID:
    """Generate a random UUID4."""
    return uuid.uuid4()


def short_id(uid: UUID) -> str:
    """Return the first 8 characters of a UUID string for display."""
    return str(uid).replace("-", "")[:8]


def deterministic_id(seed: str) -> UUID:
    """Generate a deterministic UUID5 from a seed string using a fixed namespace."""
    return uuid.uuid5(_NAMESPACE, seed)
