from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import UUID, uuid4


@dataclass
class SessionEvent:
    """A discrete event recorded during a development session."""

    id: UUID = field(default_factory=uuid4)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    event_type: str = ""
    description: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    node_id: Optional[UUID] = None


class DevSession:
    """Tracks a development session as a sequence of events, backed by an
    optional :class:`AgentBrain` for persistent state recording.

    Captures file changes, errors, commands, and decisions as
    :class:`SessionEvent` instances and delegates to the brain for
    graph-level recording.
    """

    def __init__(
        self,
        brain: Optional[Any] = None,
        session_id: Optional[str] = None,
    ) -> None:
        # brain is an AgentBrain; typed as Any to avoid circular import.
        self._brain = brain
        self.session_id = session_id if session_id is not None else str(uuid4())
        self._events: list[SessionEvent] = []
        self._start_time = datetime.now(timezone.utc)

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def on_file_change(
        self,
        file_path: str,
        change_type: str,
        diff: Optional[str] = None,
        description: str = "",
    ) -> SessionEvent:
        """Record a file change event.

        If a brain is attached, also records a CODE_STATE node via
        ``brain.record_code_change``.

        Parameters
        ----------
        file_path:
            Path to the changed file.
        change_type:
            Type of change (e.g., ``"add"``, ``"modify"``, ``"delete"``).
        diff:
            Optional diff content.
        description:
            Human-readable description of the change.

        Returns
        -------
        SessionEvent
            The recorded event.
        """
        event_data: dict[str, Any] = {
            "file_path": file_path,
            "change_type": change_type,
        }
        if diff is not None:
            event_data["diff"] = diff

        node_id: Optional[UUID] = None
        if self._brain is not None:
            meta = {"diff": diff} if diff else None
            node = self._brain.record_code_change(
                file_path=file_path,
                change_type=change_type,
                description=description or f"{change_type}: {file_path}",
                metadata=meta,
            )
            node_id = node.id

        event = SessionEvent(
            event_type="file_change",
            description=description or f"{change_type}: {file_path}",
            data=event_data,
            node_id=node_id,
        )
        self._events.append(event)
        return event

    def on_error(
        self,
        error_type: str,
        message: str,
        file_path: Optional[str] = None,
        line_number: Optional[int] = None,
        traceback: Optional[str] = None,
    ) -> SessionEvent:
        """Record an error event.

        If a brain is attached, also records an ERROR_STATE node.

        Parameters
        ----------
        error_type:
            The category of error.
        message:
            The error message.
        file_path:
            Optional file where the error occurred.
        line_number:
            Optional line number of the error.
        traceback:
            Optional traceback string.

        Returns
        -------
        SessionEvent
            The recorded event.
        """
        event_data: dict[str, Any] = {
            "error_type": error_type,
            "message": message,
        }
        if file_path is not None:
            event_data["file_path"] = file_path
        if line_number is not None:
            event_data["line_number"] = line_number
        if traceback is not None:
            event_data["traceback"] = traceback

        node_id: Optional[UUID] = None
        if self._brain is not None:
            context: dict[str, Any] = {}
            if file_path is not None:
                context["file_path"] = file_path
            if line_number is not None:
                context["line_number"] = line_number
            if traceback is not None:
                context["traceback"] = traceback
            node = self._brain.record_error(
                error_type=error_type,
                message=message,
                context=context if context else None,
            )
            node_id = node.id

        event = SessionEvent(
            event_type="error",
            description=f"{error_type}: {message}",
            data=event_data,
            node_id=node_id,
        )
        self._events.append(event)
        return event

    def on_command(
        self,
        command: str,
        output: Optional[str] = None,
        exit_code: int = 0,
    ) -> SessionEvent:
        """Record a command execution event.

        If a brain is attached, records the command as an ARTIFACT node.

        Parameters
        ----------
        command:
            The command that was executed.
        output:
            Optional command output.
        exit_code:
            The exit code of the command (defaults to 0).

        Returns
        -------
        SessionEvent
            The recorded event.
        """
        event_data: dict[str, Any] = {
            "command": command,
            "exit_code": exit_code,
        }
        if output is not None:
            event_data["output"] = output

        node_id: Optional[UUID] = None
        if self._brain is not None:
            content: dict[str, Any] = {
                "command": command,
                "exit_code": exit_code,
            }
            if output is not None:
                content["output"] = output
            node = self._brain.record_artifact(
                artifact_type="command_execution",
                content=content,
            )
            node_id = node.id

        event = SessionEvent(
            event_type="command",
            description=f"$ {command} (exit={exit_code})",
            data=event_data,
            node_id=node_id,
        )
        self._events.append(event)
        return event

    def on_decision(
        self,
        decision: str,
        rationale: str,
        context: Optional[dict[str, Any]] = None,
    ) -> SessionEvent:
        """Record a decision event.

        If a brain is attached, records via ``brain.record_decision``.

        Parameters
        ----------
        decision:
            Short description of the decision.
        rationale:
            The reasoning behind the decision.
        context:
            Optional additional context.

        Returns
        -------
        SessionEvent
            The recorded event.
        """
        event_data: dict[str, Any] = {
            "decision": decision,
            "rationale": rationale,
        }
        if context is not None:
            event_data["context"] = context

        node_id: Optional[UUID] = None
        if self._brain is not None:
            node = self._brain.record_decision(
                decision=decision,
                rationale=rationale,
            )
            node_id = node.id

        event = SessionEvent(
            event_type="decision",
            description=f"Decision: {decision}",
            data=event_data,
            node_id=node_id,
        )
        self._events.append(event)
        return event

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def get_file_history(self, file_path: str) -> list[SessionEvent]:
        """Return all file-change events for a specific file path.

        Parameters
        ----------
        file_path:
            The file path to filter by.

        Returns
        -------
        list[SessionEvent]
            Events matching the file path, in chronological order.
        """
        return [
            e for e in self._events
            if e.event_type == "file_change"
            and e.data.get("file_path") == file_path
        ]

    def get_errors_since(self, timestamp: datetime) -> list[SessionEvent]:
        """Return all error events after a given timestamp.

        Parameters
        ----------
        timestamp:
            Only errors after this time are returned.

        Returns
        -------
        list[SessionEvent]
            Matching error events in chronological order.
        """
        return [
            e for e in self._events
            if e.event_type == "error" and e.timestamp > timestamp
        ]

    def get_context_at(self, timestamp: datetime) -> dict[str, Any]:
        """Build a context snapshot at a given point in time.

        Returns a dict summarizing the session state up to *timestamp*:
        which files were most recently changed, what errors were active,
        and the last decision made.

        Parameters
        ----------
        timestamp:
            The point in time to reconstruct context for.

        Returns
        -------
        dict[str, Any]
            A dict with keys ``"recent_files"``, ``"recent_errors"``,
            ``"last_decision"``, and ``"event_count"``.
        """
        events_before = [e for e in self._events if e.timestamp <= timestamp]

        # Most recent file changes (deduplicated by file path)
        recent_files: dict[str, SessionEvent] = {}
        for e in events_before:
            if e.event_type == "file_change":
                fp = e.data.get("file_path", "")
                recent_files[fp] = e

        # Recent errors (last 5)
        errors = [e for e in events_before if e.event_type == "error"]
        recent_errors = errors[-5:]

        # Last decision
        decisions = [e for e in events_before if e.event_type == "decision"]
        last_decision = decisions[-1] if decisions else None

        return {
            "recent_files": {
                fp: {
                    "change_type": evt.data.get("change_type", ""),
                    "description": evt.description,
                    "timestamp": evt.timestamp.isoformat(),
                }
                for fp, evt in recent_files.items()
            },
            "recent_errors": [
                {
                    "error_type": e.data.get("error_type", ""),
                    "message": e.data.get("message", ""),
                    "timestamp": e.timestamp.isoformat(),
                }
                for e in recent_errors
            ],
            "last_decision": (
                {
                    "decision": last_decision.data.get("decision", ""),
                    "rationale": last_decision.data.get("rationale", ""),
                    "timestamp": last_decision.timestamp.isoformat(),
                }
                if last_decision
                else None
            ),
            "event_count": len(events_before),
        }

    def summarize(self, since: Optional[datetime] = None) -> str:
        """Return a text summary of the session.

        Parameters
        ----------
        since:
            If provided, only summarize events after this timestamp.
            If ``None``, summarizes the entire session.

        Returns
        -------
        str
            A human-readable summary of the session.
        """
        if since is not None:
            events = [e for e in self._events if e.timestamp > since]
        else:
            events = self._events

        if not events:
            return f"Session {self.session_id}: No events recorded."

        # Count by type
        type_counts: dict[str, int] = {}
        for e in events:
            type_counts[e.event_type] = type_counts.get(e.event_type, 0) + 1

        lines: list[str] = [
            f"Session {self.session_id} ({self.duration:.1f}s duration)",
            f"  Total events: {len(events)}",
        ]

        for etype, count in sorted(type_counts.items()):
            lines.append(f"    {etype}: {count}")

        # List recent events (last 10)
        recent = events[-10:]
        if recent:
            lines.append("  Recent events:")
            for e in recent:
                time_str = e.timestamp.strftime("%H:%M:%S")
                lines.append(f"    [{time_str}] {e.event_type}: {e.description}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Serialize the session to a JSON file.

        Saves session metadata, all events, and the brain state path
        (the brain itself should be saved separately via ``brain.save``).
        """
        state: dict[str, Any] = {
            "session_id": self.session_id,
            "start_time": self._start_time.isoformat(),
            "events": [
                {
                    "id": str(e.id),
                    "timestamp": e.timestamp.isoformat(),
                    "event_type": e.event_type,
                    "description": e.description,
                    "data": e.data,
                    "node_id": str(e.node_id) if e.node_id else None,
                }
                for e in self._events
            ],
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)

    @classmethod
    def load(cls, path: str) -> DevSession:
        """Load a session from a JSON file.

        Note: the brain is not restored automatically. Call
        ``session._brain = AgentBrain.load(brain_path)`` separately if
        brain-backed recording is needed.

        Parameters
        ----------
        path:
            Path to the JSON file.

        Returns
        -------
        DevSession
            The restored session (without a brain attached).
        """
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)

        session = cls(
            brain=None,
            session_id=state.get("session_id"),
        )
        start_str = state.get("start_time")
        if start_str:
            session._start_time = datetime.fromisoformat(start_str)

        for event_data in state.get("events", []):
            node_id_str = event_data.get("node_id")
            event = SessionEvent(
                id=UUID(event_data["id"]),
                timestamp=datetime.fromisoformat(event_data["timestamp"]),
                event_type=event_data.get("event_type", ""),
                description=event_data.get("description", ""),
                data=event_data.get("data", {}),
                node_id=UUID(node_id_str) if node_id_str else None,
            )
            session._events.append(event)

        return session

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def duration(self) -> float:
        """Elapsed time in seconds since the session started."""
        now = datetime.now(timezone.utc)
        return (now - self._start_time).total_seconds()

    @property
    def event_count(self) -> int:
        """Total number of events recorded in this session."""
        return len(self._events)
