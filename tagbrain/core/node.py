from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import UUID, uuid4


class NodeKind(Enum):
    CODE_STATE = "code_state"
    TASK_STATE = "task_state"
    IDEA_STATE = "idea_state"
    ERROR_STATE = "error_state"
    ARTIFACT = "artifact"
    CHECKPOINT = "checkpoint"
    AGENT_STATE = "agent_state"


class NodeStatus(Enum):
    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    SUPERSEDED = "superseded"


@dataclass(frozen=True)
class NodeVersion:
    version_id: UUID
    timestamp: datetime
    data: dict[str, Any]
    status: NodeStatus
    metadata: dict[str, Any]
    parent_version: Optional[UUID]


@dataclass
class Node:
    kind: NodeKind
    label: str
    id: UUID = field(default_factory=uuid4)
    versions: list[NodeVersion] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    tags: set[str] = field(default_factory=set)

    @property
    def current(self) -> Optional[NodeVersion]:
        """Return the latest version, or None if no versions exist."""
        if not self.versions:
            return None
        return self.versions[-1]

    @property
    def status(self) -> Optional[NodeStatus]:
        """Return the status of the current (latest) version."""
        current = self.current
        if current is None:
            return None
        return current.status

    def evolve(
        self,
        data: dict[str, Any],
        status: Optional[NodeStatus] = None,
        metadata: Optional[dict[str, Any]] = None,
        timestamp: Optional[datetime] = None,
    ) -> NodeVersion:
        """Create a new version, append it to the history, and link to the parent version.

        If *status* is not provided, the current version's status is carried
        forward.  If there is no current version the status defaults to PENDING.

        Returns the newly created ``NodeVersion``.
        """
        parent_id: Optional[UUID] = None
        if self.versions:
            parent_id = self.versions[-1].version_id

        resolved_status = status
        if resolved_status is None:
            resolved_status = self.status if self.status is not None else NodeStatus.PENDING

        version = NodeVersion(
            version_id=uuid4(),
            timestamp=timestamp if timestamp is not None else datetime.now(timezone.utc),
            data=data,
            status=resolved_status,
            metadata=metadata if metadata is not None else {},
            parent_version=parent_id,
        )

        self.versions.append(version)
        return version

    def at_time(self, t: datetime) -> Optional[NodeVersion]:
        """Return the version that was current at time *t*.

        Uses binary search (via ``bisect``) over the sorted version timestamps
        to find the latest version whose timestamp is <= *t*.  Returns ``None``
        if *t* predates all versions.
        """
        if not self.versions:
            return None

        timestamps = [v.timestamp for v in self.versions]
        idx = bisect.bisect_right(timestamps, t)

        if idx == 0:
            return None

        return self.versions[idx - 1]

    def history_since(self, t: datetime) -> list[NodeVersion]:
        """Return all versions whose timestamp is strictly after *t*."""
        if not self.versions:
            return []

        timestamps = [v.timestamp for v in self.versions]
        idx = bisect.bisect_right(timestamps, t)

        return self.versions[idx:]
