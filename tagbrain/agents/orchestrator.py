from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any, Optional, Protocol, runtime_checkable
from uuid import UUID, uuid4

from tagbrain.core.edge import EdgeKind
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.mutation import Mutation, MutationBatch, MutationType
from tagbrain.core.node import Node, NodeKind, NodeStatus


class ModelRole(Enum):
    """Role classification for model agents in the orchestration system."""

    PLANNER = auto()
    EXECUTOR = auto()
    REVIEWER = auto()
    SPECIALIST = auto()


@runtime_checkable
class ModelInterface(Protocol):
    """Protocol for model backends that can generate text from a prompt."""

    async def generate(self, prompt: str, context: dict[str, Any]) -> str:
        """Generate a response given a prompt and context dictionary."""
        ...

    @property
    def model_id(self) -> str:
        """Return the unique identifier for this model."""
        ...


@dataclass
class ModelAgent:
    """A registered agent with a role, interface, and capability set."""

    id: str
    role: ModelRole
    interface: ModelInterface
    capabilities: set[str] = field(default_factory=set)
    assigned_nodes: list[UUID] = field(default_factory=list)


class Orchestrator:
    """Coordinates multiple model agents to collaboratively work toward a target graph.

    Manages agent registration, work assignment based on capabilities and roles,
    parallel execution of agent steps, and conflict resolution when multiple
    agents propose mutations to the same node.
    """

    def __init__(self, brain: Any) -> None:
        # brain is an AgentBrain; typed as Any to avoid circular import.
        self._brain = brain
        self._agents: dict[str, ModelAgent] = {}
        self._execution_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Agent registration
    # ------------------------------------------------------------------

    def register_agent(
        self,
        agent_id: str,
        role: ModelRole,
        interface: ModelInterface,
        capabilities: Optional[set[str]] = None,
    ) -> ModelAgent:
        """Register a new agent with the orchestrator.

        Parameters
        ----------
        agent_id:
            Unique identifier for the agent.
        role:
            The role this agent plays (PLANNER, EXECUTOR, etc.).
        interface:
            The model interface used to generate responses.
        capabilities:
            A set of capability tags describing what this agent can do
            (e.g., ``{"python", "testing", "refactoring"}``).

        Returns
        -------
        ModelAgent
            The newly registered agent.
        """
        agent = ModelAgent(
            id=agent_id,
            role=role,
            interface=interface,
            capabilities=capabilities if capabilities is not None else set(),
        )
        self._agents[agent_id] = agent
        return agent

    # ------------------------------------------------------------------
    # Work assignment
    # ------------------------------------------------------------------

    def assign_work(self) -> dict[str, list[Node]]:
        """Look at the target graph, find unassigned PENDING task nodes, and
        match them to agents by capabilities and role.

        Returns
        -------
        dict[str, list[Node]]
            Mapping from agent_id to the list of nodes assigned to that agent.
        """
        if self._brain.target_mode is None:
            return {}

        target_graph = self._brain.target_mode.get_target()

        # Gather all PENDING task nodes from the target graph
        pending_nodes = [
            n for n in target_graph.nodes_by_kind(NodeKind.TASK_STATE)
            if n.status == NodeStatus.PENDING
        ]

        # Collect already-assigned node IDs
        already_assigned: set[UUID] = set()
        for agent in self._agents.values():
            already_assigned.update(agent.assigned_nodes)

        unassigned = [n for n in pending_nodes if n.id not in already_assigned]

        assignments: dict[str, list[Node]] = {aid: [] for aid in self._agents}

        for node in unassigned:
            best_agent = self._match_agent(node)
            if best_agent is not None:
                best_agent.assigned_nodes.append(node.id)
                assignments[best_agent.id].append(node)

        return assignments

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    async def execute_step(self) -> list[Mutation]:
        """Execute one round of agent work.

        Steps:
        1. Assign unassigned work to agents.
        2. For each agent with assigned nodes, build a prompt and call generate.
        3. Parse responses into mutations.
        4. Resolve conflicts for nodes addressed by multiple agents.
        5. Apply resulting mutations to the brain.

        Returns
        -------
        list[Mutation]
            All mutations applied during this step.
        """
        assignments = self.assign_work()
        all_mutations: list[Mutation] = []

        # Collect per-agent tasks as coroutines
        agent_tasks: list[tuple[str, list[Node]]] = []
        for agent_id, nodes in assignments.items():
            if nodes:
                agent_tasks.append((agent_id, nodes))

        # Run agents concurrently
        agent_results: dict[str, list[Mutation]] = {}
        if agent_tasks:
            coros = [
                self._run_agent(agent_id, nodes)
                for agent_id, nodes in agent_tasks
            ]
            results = await asyncio.gather(*coros, return_exceptions=True)
            for (agent_id, _), result in zip(agent_tasks, results):
                if isinstance(result, BaseException):
                    # Log the error but continue with other agents
                    self._execution_log.append({
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "agent_id": agent_id,
                        "error": str(result),
                    })
                    agent_results[agent_id] = []
                else:
                    agent_results[agent_id] = result

        # Resolve conflicts: group mutations by target_id
        mutations_by_target: dict[UUID, list[Mutation]] = {}
        for agent_id, mutations in agent_results.items():
            for m in mutations:
                mutations_by_target.setdefault(m.target_id, []).append(m)

        resolved: list[Mutation] = []
        for target_id, candidates in mutations_by_target.items():
            if len(candidates) == 1:
                resolved.append(candidates[0])
            else:
                winner = self.resolve_conflict(target_id, candidates)
                resolved.append(winner)

        # Apply mutations to the brain's graph
        for mutation in resolved:
            try:
                batch = MutationBatch(description=f"orchestrator-step")
                batch.add(mutation)
                applied = self._brain.current_graph.apply_batch(batch)
                all_mutations.extend(applied)
            except (KeyError, ValueError):
                # Skip mutations that cannot be applied
                pass

        # Log this execution step
        self._execution_log.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agents_involved": list(agent_results.keys()),
            "mutations_applied": len(all_mutations),
        })

        return all_mutations

    def resolve_conflict(self, node_id: UUID, mutations: list[Mutation]) -> Mutation:
        """Resolve a conflict when multiple agents propose mutations for the same node.

        Picks the mutation with the most complete ``after_state`` (measured by
        the number of keys in the after_state dict).

        Parameters
        ----------
        node_id:
            The node ID that is being contested.
        mutations:
            The list of competing mutations.

        Returns
        -------
        Mutation
            The winning mutation.
        """
        if not mutations:
            raise ValueError("Cannot resolve conflict with empty mutation list")

        if len(mutations) == 1:
            return mutations[0]

        # Score by completeness of after_state
        def completeness(m: Mutation) -> int:
            if m.after_state is None:
                return 0
            return len(m.after_state)

        return max(mutations, key=completeness)

    # ------------------------------------------------------------------
    # Progress reporting
    # ------------------------------------------------------------------

    def get_agent_progress(self, agent_id: str) -> dict[str, Any]:
        """Return progress information for a specific agent.

        Parameters
        ----------
        agent_id:
            The identifier of the agent to query.

        Returns
        -------
        dict[str, Any]
            Contains the agent's role, capabilities, assigned node count,
            and completion statistics.
        """
        agent = self._agents.get(agent_id)
        if agent is None:
            return {"error": f"Agent {agent_id} not found"}

        total_assigned = len(agent.assigned_nodes)
        completed = 0
        active = 0
        pending = 0

        for node_id in agent.assigned_nodes:
            # Check in both current and target graphs
            node = self._brain.current_graph.get_node(node_id)
            if node is None and self._brain.target_mode is not None:
                node = self._brain.target_mode.get_target().get_node(node_id)

            if node is None:
                continue

            if node.status == NodeStatus.COMPLETED:
                completed += 1
            elif node.status == NodeStatus.ACTIVE:
                active += 1
            else:
                pending += 1

        return {
            "agent_id": agent.id,
            "role": agent.role.value,
            "capabilities": sorted(agent.capabilities),
            "total_assigned": total_assigned,
            "completed": completed,
            "active": active,
            "pending": pending,
            "completion_ratio": completed / total_assigned if total_assigned > 0 else 0.0,
        }

    def get_overall_progress(self) -> dict[str, Any]:
        """Return aggregate progress across all agents.

        Returns
        -------
        dict[str, Any]
            Contains agent count, total assigned/completed nodes, and per-agent
            summaries.
        """
        total_assigned = 0
        total_completed = 0
        agent_summaries: list[dict[str, Any]] = []

        for agent_id in self._agents:
            progress = self.get_agent_progress(agent_id)
            total_assigned += progress.get("total_assigned", 0)
            total_completed += progress.get("completed", 0)
            agent_summaries.append(progress)

        return {
            "agent_count": len(self._agents),
            "total_assigned": total_assigned,
            "total_completed": total_completed,
            "overall_completion_ratio": (
                total_completed / total_assigned if total_assigned > 0 else 0.0
            ),
            "agents": agent_summaries,
            "execution_steps": len(self._execution_log),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _match_agent(self, node: Node) -> Optional[ModelAgent]:
        """Find the best agent for a given node based on role and capabilities.

        Matching priority:
        1. EXECUTOR agents whose capabilities overlap with node tags.
        2. SPECIALIST agents whose capabilities overlap with node tags.
        3. Any EXECUTOR agent (generic fallback).
        4. Any available agent.
        """
        node_tags = node.tags
        current_version = node.current
        if current_version is not None:
            # Also consider data hints
            role_hint = current_version.data.get("role", "")
            if role_hint:
                node_tags = node_tags | {role_hint}

        best_agent: Optional[ModelAgent] = None
        best_score: int = -1

        for agent in self._agents.values():
            score = 0

            # Capability overlap
            overlap = len(agent.capabilities & node_tags)
            score += overlap * 10

            # Role preference
            if agent.role == ModelRole.EXECUTOR:
                score += 5
            elif agent.role == ModelRole.SPECIALIST and overlap > 0:
                score += 8
            elif agent.role == ModelRole.PLANNER:
                score += 2
            elif agent.role == ModelRole.REVIEWER:
                score += 1

            # Penalize overloaded agents
            score -= len(agent.assigned_nodes)

            if score > best_score:
                best_score = score
                best_agent = agent

        return best_agent

    async def _run_agent(
        self, agent_id: str, nodes: list[Node]
    ) -> list[Mutation]:
        """Run a single agent on its assigned nodes.

        Builds a prompt describing the assigned tasks, calls the agent's
        generate method, and parses the response into mutations.
        """
        agent = self._agents[agent_id]
        now = datetime.now(timezone.utc)

        # Build prompt from assigned nodes
        prompt_parts: list[str] = [
            f"You are acting as a {agent.role.value} agent.",
            f"Your capabilities: {', '.join(sorted(agent.capabilities)) or 'general'}",
            "",
            "Assigned tasks:",
        ]

        node_context: dict[str, Any] = {"nodes": []}

        for node in nodes:
            current_version = node.current
            node_info = {
                "id": str(node.id),
                "kind": node.kind.value,
                "label": node.label,
                "status": node.status.value if node.status else "unknown",
                "data": dict(current_version.data) if current_version else {},
            }
            node_context["nodes"].append(node_info)
            prompt_parts.append(
                f"  - [{node.kind.value}] {node.label} (status: {node.status.value if node.status else 'unknown'})"
            )

        prompt_parts.append("")
        prompt_parts.append("Generate a plan to address these tasks. For each task, describe the action to take.")

        prompt = "\n".join(prompt_parts)

        # Call the model interface
        response = await agent.interface.generate(prompt, node_context)

        # Parse response into mutations
        mutations = self._parse_response(response, nodes, now)

        return mutations

    @staticmethod
    def _parse_response(
        response: str,
        nodes: list[Node],
        timestamp: datetime,
    ) -> list[Mutation]:
        """Parse a model response into mutations.

        Simple heuristic: for each assigned node, create an EVOLVE_NODE mutation
        that advances the node to ACTIVE status with the response text as context.
        If the response contains completion indicators, set to COMPLETED instead.
        """
        mutations: list[Mutation] = []
        response_lower = response.lower()

        for node in nodes:
            # Determine the target status based on response content
            if any(
                indicator in response_lower
                for indicator in ("completed", "done", "finished", "resolved")
            ):
                target_status = NodeStatus.COMPLETED
            else:
                target_status = NodeStatus.ACTIVE

            current_version = node.current
            before_state = {
                "id": str(node.id),
                "kind": node.kind.value,
                "label": node.label,
                "status": node.status.value if node.status else "pending",
                "data": dict(current_version.data) if current_version else {},
            }

            after_state = {
                "id": str(node.id),
                "kind": node.kind.value,
                "label": node.label,
                "status": target_status.value,
                "data": {
                    **(dict(current_version.data) if current_version else {}),
                    "agent_response": response[:500],  # Truncate long responses
                },
            }

            mutation = Mutation(
                id=uuid4(),
                type=MutationType.EVOLVE_NODE,
                timestamp=timestamp,
                target_id=node.id,
                before_state=before_state,
                after_state=after_state,
            )
            mutations.append(mutation)

        return mutations
