from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from tagbrain.core.graph import TemporalGraph
from tagbrain.serialization.codec import GraphCodec


class PersistenceManager:
    """Disk-based persistence for graphs and agent brains.

    All data is stored as JSON files under a configurable base directory
    (defaults to ``.tagbrain/`` in the current working directory).  The
    :class:`GraphCodec` handles encoding and decoding of all graph types.
    """

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self._base_dir = base_dir if base_dir is not None else Path(".tagbrain")
        self._codec = GraphCodec()

    # ------------------------------------------------------------------
    # Brain persistence
    # ------------------------------------------------------------------

    def save_brain(self, brain: "AgentBrain", name: str = "default") -> Path:  # noqa: F821 — forward ref
        """Persist an :class:`AgentBrain` to disk.

        Creates the directory ``<base_dir>/<name>/`` and writes:

        * ``current_graph.json`` -- the active graph
        * ``target_graph.json``  -- the target graph (only if a target is set)
        * ``timeline.json``      -- the full mutation timeline
        * ``metadata.json``      -- lightweight summary for quick inspection

        Returns the directory path.
        """
        from tagbrain.agents.brain import AgentBrain  # noqa: F811 — deferred import

        brain_dir = self._base_dir / name
        brain_dir.mkdir(parents=True, exist_ok=True)

        # Current graph
        self.save_graph(brain.current_graph, brain_dir / "current_graph.json")

        # Target graph (optional)
        target_path = brain_dir / "target_graph.json"
        if brain.target_mode is not None:
            target_graph = brain.target_mode.get_target()
            self.save_graph(target_graph, target_path)
        elif target_path.exists():
            target_path.unlink()

        # Timeline
        timeline_data: list[dict[str, Any]] = [
            self._codec.encode_mutation(m) for m in brain.timeline._entries
        ]
        self._write_json(brain_dir / "timeline.json", timeline_data)

        # Metadata
        metadata: dict[str, Any] = {
            "graph_id": brain.current_graph.graph_id,
            "created_at": brain.current_graph.created_at.isoformat(),
            "mutation_count": brain.current_graph.mutation_count,
            "node_count": brain.current_graph.node_count,
            "edge_count": brain.current_graph.edge_count,
        }
        self._write_json(brain_dir / "metadata.json", metadata)

        return brain_dir

    def load_brain(self, name: str = "default") -> "AgentBrain":  # noqa: F821
        """Reconstruct an :class:`AgentBrain` from a previously saved directory.

        Reads ``current_graph.json``, ``target_graph.json`` (if present),
        and ``timeline.json`` to rebuild the brain's state.
        """
        from tagbrain.agents.brain import AgentBrain  # noqa: F811

        brain_dir = self._base_dir / name
        if not brain_dir.is_dir():
            raise FileNotFoundError(f"Brain save directory not found: {brain_dir}")

        brain = AgentBrain()

        # Current graph
        brain.current_graph = self.load_graph(brain_dir / "current_graph.json")

        # Target graph
        target_path = brain_dir / "target_graph.json"
        if target_path.exists():
            from tagbrain.targets.fixed_target import FixedTarget

            target_graph = self.load_graph(target_path)
            brain.target_mode = FixedTarget(target_graph)

        # Timeline
        timeline_path = brain_dir / "timeline.json"
        if timeline_path.exists():
            timeline_data = self._read_json(timeline_path)
            for entry in timeline_data:
                mutation = self._codec.decode_mutation(entry)
                brain.timeline.append(mutation)

        return brain

    # ------------------------------------------------------------------
    # Graph persistence
    # ------------------------------------------------------------------

    def save_graph(self, graph: TemporalGraph, path: Path) -> None:
        """Encode a :class:`TemporalGraph` and write it to *path* as JSON."""
        data = self._codec.encode_graph(graph)
        self._write_json(path, data)

    def load_graph(self, path: Path) -> TemporalGraph:
        """Read a JSON file at *path* and decode it into a :class:`TemporalGraph`."""
        data = self._read_json(path)
        return self._codec.decode_graph(data)

    # ------------------------------------------------------------------
    # Directory listing
    # ------------------------------------------------------------------

    def list_saves(self) -> list[str]:
        """Return the names of all saved brains under the base directory.

        Each name corresponds to a subdirectory of ``base_dir`` that
        contains at least a ``current_graph.json`` file.
        """
        if not self._base_dir.is_dir():
            return []
        results: list[str] = []
        for child in sorted(self._base_dir.iterdir()):
            if child.is_dir() and (child / "current_graph.json").exists():
                results.append(child.name)
        return results

    # ------------------------------------------------------------------
    # Portable export
    # ------------------------------------------------------------------

    def export_portable(self, brain: "AgentBrain", output_path: Path) -> None:  # noqa: F821
        """Write a single self-contained JSON file with everything.

        The file contains the current graph, the target graph (if set),
        and the full timeline -- sufficient to reconstruct the brain.
        """
        from tagbrain.agents.brain import AgentBrain  # noqa: F811

        payload: dict[str, Any] = {
            "current_graph": self._codec.encode_graph(brain.current_graph),
            "target_graph": (
                self._codec.encode_graph(brain.target_mode.get_target())
                if brain.target_mode is not None
                else None
            ),
            "timeline": [
                self._codec.encode_mutation(m) for m in brain.timeline._entries
            ],
            "metadata": {
                "graph_id": brain.current_graph.graph_id,
                "created_at": brain.current_graph.created_at.isoformat(),
                "mutation_count": brain.current_graph.mutation_count,
                "node_count": brain.current_graph.node_count,
                "edge_count": brain.current_graph.edge_count,
            },
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_json(output_path, payload)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        """Write *data* to *path* as pretty-printed JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)

    @staticmethod
    def _read_json(path: Path) -> Any:
        """Read and return parsed JSON from *path*."""
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
