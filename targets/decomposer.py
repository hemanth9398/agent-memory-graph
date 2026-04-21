from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional
from uuid import UUID

from tagbrain.core.edge import EdgeKind
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.node import NodeKind, NodeStatus


@dataclass
class TaskSpec:
    """High-level specification of a task that can be decomposed into a graph."""

    description: str
    subtasks: list[str] = field(default_factory=list)
    acceptance_criteria: list[str] = field(default_factory=list)
    dependencies: dict[str, list[str]] = field(default_factory=dict)  # subtask -> depends_on list
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class DecompositionResult:
    """The output of decomposing a TaskSpec into a TemporalGraph."""

    target_graph: TemporalGraph
    task_node_mapping: dict[str, UUID]  # subtask description -> node ID
    critical_path: list[UUID]  # Longest dependency chain (node IDs)
    estimated_mutations: int


class TaskDecomposer:
    """Converts a :class:`TaskSpec` into a :class:`TemporalGraph` of task and idea nodes."""

    def decompose(self, task: TaskSpec) -> DecompositionResult:
        """Build a target graph from *task*.

        Steps:
        1. Create a new TemporalGraph.
        2. Add a root TASK_STATE node for the main task description.
        3. For each subtask, add a TASK_STATE node with a CONTAINS edge from root.
        4. For each acceptance criterion, add an IDEA_STATE node with a
           DEPENDENCY edge *to* its related task (root if no subtask match).
        5. For each entry in ``task.dependencies``, add DEPENDENCY edges
           between the named subtask nodes.
        6. Compute the critical path (longest path through DEPENDENCY edges).
        7. Estimate mutations as ``2 * node_count + edge_count``.
        """
        graph = TemporalGraph()
        mapping: dict[str, UUID] = {}

        # -- 1 & 2: root node -------------------------------------------
        root = graph.add_node(
            kind=NodeKind.TASK_STATE,
            label=task.description,
            data={"role": "root", "context": task.context},
            status=NodeStatus.PENDING,
        )
        mapping[task.description] = root.id

        # -- 3: subtask nodes -------------------------------------------
        for subtask in task.subtasks:
            node = graph.add_node(
                kind=NodeKind.TASK_STATE,
                label=subtask,
                data={"role": "subtask"},
                status=NodeStatus.PENDING,
            )
            mapping[subtask] = node.id
            graph.add_edge(
                source_id=root.id,
                target_id=node.id,
                kind=EdgeKind.CONTAINS,
            )

        # -- 4: acceptance criteria nodes --------------------------------
        for criterion in task.acceptance_criteria:
            idea_node = graph.add_node(
                kind=NodeKind.IDEA_STATE,
                label=criterion,
                data={"role": "acceptance_criterion"},
                status=NodeStatus.PENDING,
            )
            # Link the criterion to its most relevant subtask.  If the
            # criterion text is also a key in dependencies we attach it
            # there; otherwise it hangs off the root.
            parent_id = root.id
            for subtask_desc, _ in task.dependencies.items():
                if subtask_desc in mapping:
                    parent_id = mapping[subtask_desc]
                    break
            graph.add_edge(
                source_id=idea_node.id,
                target_id=parent_id,
                kind=EdgeKind.DEPENDENCY,
            )

        # -- 5: inter-subtask dependency edges ---------------------------
        for subtask_desc, depends_on_list in task.dependencies.items():
            if subtask_desc not in mapping:
                continue
            subtask_id = mapping[subtask_desc]
            for dep_desc in depends_on_list:
                if dep_desc not in mapping:
                    continue
                dep_id = mapping[dep_desc]
                # subtask depends on dep  =>  dep -> subtask (DEPENDENCY)
                graph.add_edge(
                    source_id=dep_id,
                    target_id=subtask_id,
                    kind=EdgeKind.DEPENDENCY,
                )

        # -- 6: critical path (longest path via DEPENDENCY edges) --------
        critical_path = self._longest_dependency_path(graph)

        # -- 7: estimate mutations ---------------------------------------
        estimated_mutations = 2 * graph.node_count + graph.edge_count

        return DecompositionResult(
            target_graph=graph,
            task_node_mapping=mapping,
            critical_path=critical_path,
            estimated_mutations=estimated_mutations,
        )

    def decompose_from_description(
        self,
        description: str,
        context: Optional[dict[str, Any]] = None,
    ) -> DecompositionResult:
        """Heuristic decomposition: split *description* into subtasks by lines/sentences.

        Creates a :class:`TaskSpec` and delegates to :meth:`decompose`.
        """
        # Split on newlines first; fall back to sentence-ending punctuation.
        raw_lines = [
            line.strip()
            for line in description.replace(". ", ".\n").splitlines()
            if line.strip()
        ]

        if len(raw_lines) <= 1:
            # Only one chunk -- use it as the main description with no subtasks.
            spec = TaskSpec(
                description=description.strip(),
                context=context if context is not None else {},
            )
        else:
            main = raw_lines[0]
            subtasks = raw_lines[1:]
            spec = TaskSpec(
                description=main,
                subtasks=subtasks,
                context=context if context is not None else {},
            )

        return self.decompose(spec)

    def merge_targets(
        self,
        targets: list[TemporalGraph],
        resolution_strategy: str = "union",
    ) -> TemporalGraph:
        """Merge multiple target graphs into one.

        ``"union"`` strategy: copy all nodes and edges from every target
        into a single graph, skipping duplicates identified by
        ``(label, kind)`` for nodes and ``(source_id, target_id, kind)``
        for edges.
        """
        merged = TemporalGraph()

        if resolution_strategy != "union":
            raise ValueError(
                f"Unsupported resolution_strategy: {resolution_strategy!r}; "
                f"only 'union' is currently supported"
            )

        seen_node_keys: dict[tuple[str, NodeKind], UUID] = {}
        # old_id -> merged_id so edge endpoints can be remapped
        id_remap: dict[UUID, UUID] = {}
        seen_edge_keys: set[tuple[UUID, UUID, EdgeKind]] = set()

        for graph in targets:
            # --- nodes ---
            for node in graph.active_nodes():
                key = (node.label, node.kind)
                if key in seen_node_keys:
                    id_remap[node.id] = seen_node_keys[key]
                    continue

                current = node.current
                new_node = merged.add_node(
                    kind=node.kind,
                    label=node.label,
                    data=dict(current.data) if current else {},
                    status=current.status if current else NodeStatus.PENDING,
                    tags=set(node.tags) if node.tags else None,
                    metadata=dict(current.metadata) if current else None,
                )
                seen_node_keys[key] = new_node.id
                id_remap[node.id] = new_node.id

            # --- edges ---
            for edge in graph.active_edges():
                src = id_remap.get(edge.source_id)
                tgt = id_remap.get(edge.target_id)
                if src is None or tgt is None:
                    # One of the endpoints was filtered out (e.g. superseded)
                    continue
                edge_key = (src, tgt, edge.kind)
                if edge_key in seen_edge_keys:
                    continue
                seen_edge_keys.add(edge_key)
                merged.add_edge(
                    source_id=src,
                    target_id=tgt,
                    kind=edge.kind,
                    weight=edge.weight,
                    metadata=dict(edge.metadata),
                )

        return merged

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _longest_dependency_path(graph: TemporalGraph) -> list[UUID]:
        """Return the longest path through DEPENDENCY edges (critical path).

        Uses a DFS-based dynamic-programming approach on the DAG of
        active DEPENDENCY edges.
        """
        # Build adjacency for active DEPENDENCY edges
        adj: dict[UUID, list[UUID]] = {}
        in_degree: dict[UUID, int] = {}
        involved: set[UUID] = set()

        for edge in graph.active_edges():
            if edge.kind != EdgeKind.DEPENDENCY:
                continue
            involved.add(edge.source_id)
            involved.add(edge.target_id)
            adj.setdefault(edge.source_id, []).append(edge.target_id)
            in_degree.setdefault(edge.source_id, 0)
            in_degree[edge.target_id] = in_degree.get(edge.target_id, 0) + 1

        if not involved:
            return []

        # Topological sort (Kahn's)
        queue: deque[UUID] = deque(
            nid for nid in involved if in_degree.get(nid, 0) == 0
        )
        topo_order: list[UUID] = []
        while queue:
            nid = queue.popleft()
            topo_order.append(nid)
            for neighbor in adj.get(nid, []):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        # DP: longest path ending at each node
        dist: dict[UUID, int] = {nid: 0 for nid in involved}
        predecessor: dict[UUID, Optional[UUID]] = {nid: None for nid in involved}

        for nid in topo_order:
            for neighbor in adj.get(nid, []):
                if dist[nid] + 1 > dist[neighbor]:
                    dist[neighbor] = dist[nid] + 1
                    predecessor[neighbor] = nid

        # Trace back from the node with the largest distance
        if not dist:
            return []

        end_node = max(dist, key=lambda n: dist[n])
        path: list[UUID] = []
        current: Optional[UUID] = end_node
        while current is not None:
            path.append(current)
            current = predecessor[current]
        path.reverse()
        return path
