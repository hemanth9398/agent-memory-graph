"""Phase 2 — GraphPPOLoop.

Implements an iterative graph-update loop inspired by Proximal Policy
Optimisation (PPO).  The analogy is:

* **Policy** → the current graph state.
* **Reference policy (old policy)** → the seed/initial graph (v0).
* **Reward** → reduction in divergence from the *target* graph.
* **KL constraint** → if the current graph drifts too far from v0 (the
  composite divergence between current and reference exceeds *kl_clip*),
  the mutation batch is **rejected** and the previous state is restored
  (hard clip).  This prevents the graph from restructuring itself too
  aggressively in a single pass, mirroring PPO's clipped surrogate.

Each iteration:
1. Ask the :class:`~tagbrain.optimization.scheduler.MutationScheduler` for
   the next batch of mutations.
2. Apply them tentatively.
3. Compute the current→reference KL divergence (structural + semantic).
4. If the divergence exceeds *kl_clip*, reject the batch and roll back.
5. Record a versioned :class:`~tagbrain.temporal.snapshot.Snapshot`.
6. Record a :class:`LoopIteration` in the history.
7. Check for convergence (target divergence < threshold) or budget exhaustion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from tagbrain.core.edge import EdgeKind, EdgeWeight
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.mutation import Mutation, MutationBatch
from tagbrain.core.node import NodeKind, NodeStatus
from tagbrain.optimization.divergence import DivergenceEngine, DivergenceScore
from tagbrain.optimization.scheduler import MutationScheduler, SchedulerConfig, SchedulerStrategy
from tagbrain.temporal.snapshot import SnapshotManager


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class LoopIteration:
    """Record of a single PPO-loop iteration."""

    iteration: int
    target_divergence: DivergenceScore
    """Divergence between current graph and target *after* this iteration."""

    reference_divergence: DivergenceScore
    """Divergence between current graph and reference (v0) *after* this
    iteration — acts as the KL proxy."""

    mutations_applied: int
    """Number of mutations that were actually committed."""

    mutations_rejected: int
    """Number of mutations that were rolled back due to KL clip."""

    accepted: bool
    """Whether the batch was accepted (True) or fully rejected (False)."""

    snapshot_label: str
    """Label of the snapshot captured at this iteration."""


@dataclass
class PPOLoopResult:
    """Final output of :class:`GraphPPOLoop.run`."""

    final_graph: TemporalGraph
    """The graph state after the loop terminates."""

    converged: bool
    """True if the target-divergence fell below *convergence_threshold*."""

    iterations: list[LoopIteration]
    """Per-iteration records, useful for convergence plots."""

    total_mutations_applied: int
    """Total mutations committed across all accepted iterations."""

    final_target_divergence: float
    """Composite divergence from target at loop termination."""

    final_reference_divergence: float
    """Composite divergence from the v0 reference at loop termination."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class PPOConfig:
    """Configuration for :class:`GraphPPOLoop`."""

    max_iterations: int = 50
    """Hard cap on the number of update iterations."""

    convergence_threshold: float = 0.05
    """Target-divergence composite score below which the loop stops."""

    kl_clip: float = 0.4
    """Maximum allowed composite divergence between the current graph and
    the reference (v0) graph.  If exceeded the batch is rejected."""

    snapshot_every: int = 1
    """Capture a snapshot every N accepted iterations (1 = every iteration)."""

    scheduler_strategy: SchedulerStrategy = SchedulerStrategy.PLANNED
    """Which :class:`~tagbrain.optimization.scheduler.SchedulerStrategy` to use."""


# ---------------------------------------------------------------------------
# Main loop class
# ---------------------------------------------------------------------------


class GraphPPOLoop:
    """Iteratively updates a graph toward a target using PPO-style KL clipping.

    Parameters
    ----------
    config:
        Loop configuration.  Defaults are sensible for most tasks.

    Example
    -------
    >>> from tagbrain.agents.seed_generator import GraphSeedGenerator
    >>> from tagbrain.agents.ppo_loop import GraphPPOLoop
    >>> seed = GraphSeedGenerator().generate("How does attention work?")
    >>> # Build a simple target (e.g. same as seed for a trivial test)
    >>> result = GraphPPOLoop().run(
    ...     current=seed.graph,
    ...     target=seed.graph,
    ...     reference=seed.graph,
    ... )
    >>> result.converged
    True
    """

    def __init__(self, config: Optional[PPOConfig] = None) -> None:
        self._cfg = config if config is not None else PPOConfig()
        self._divergence_engine = DivergenceEngine()
        self._snapshots = SnapshotManager()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        current: TemporalGraph,
        target: TemporalGraph,
        reference: Optional[TemporalGraph] = None,
    ) -> PPOLoopResult:
        """Run the PPO-style graph update loop.

        Parameters
        ----------
        current:
            The starting graph (typically the seed from Phase 1).
        target:
            The desired final graph state that the loop tries to reach.
        reference:
            The v0 anchor graph for KL divergence checking.  If omitted,
            a deep copy of *current* is used (i.e. the seed itself is the
            reference, which is the normal usage).

        Returns
        -------
        PPOLoopResult
            Contains the final graph, convergence flag, and full history.
        """
        if reference is None:
            reference = _deep_copy_graph(current)

        # Working graph — we mutate this in place
        working = _deep_copy_graph(current)

        scheduler = MutationScheduler(
            config=SchedulerConfig(
                strategy=self._cfg.scheduler_strategy,
                convergence_threshold=self._cfg.convergence_threshold,
            )
        )

        iterations: list[LoopIteration] = []
        total_applied = 0
        converged = False

        # Capture v0 snapshot
        self._snapshots.capture(working, label="v0-seed")

        for i in range(self._cfg.max_iterations):
            # 1. Check convergence before applying more mutations
            target_div = self._divergence_engine.compute(
                working, target, mutation_count=total_applied
            )
            if target_div.composite <= self._cfg.convergence_threshold:
                converged = True
                # Record a final iteration entry
                ref_div = self._divergence_engine.compute(working, reference)
                iterations.append(
                    LoopIteration(
                        iteration=i,
                        target_divergence=target_div,
                        reference_divergence=ref_div,
                        mutations_applied=0,
                        mutations_rejected=0,
                        accepted=True,
                        snapshot_label=f"converged-iter-{i}",
                    )
                )
                self._snapshots.capture(working, label=f"converged-iter-{i}")
                break

            # 2. Get the next batch from the scheduler
            batch: MutationBatch = scheduler.next_step(working, target)
            if not batch.mutations:
                # Nothing more to do
                break

            # 3. Tentatively apply the batch to a copy
            trial = _deep_copy_graph(working)
            applied_mutations: list[Mutation] = []
            try:
                applied_mutations = trial.apply_batch(batch)
            except (KeyError, ValueError):
                # Malformed batch — skip this iteration
                continue

            # 4. KL check: how far has the trial graph drifted from v0?
            kl_div = self._divergence_engine.compute(trial, reference)
            rejected_count = 0
            accepted = True

            if kl_div.composite > self._cfg.kl_clip:
                # Hard reject — roll back by not promoting the trial
                rejected_count = len(applied_mutations)
                accepted = False
            else:
                # Accept — promote trial to working
                working = trial
                total_applied += len(applied_mutations)
                # Notify scheduler
                for m in applied_mutations:
                    scheduler.on_mutation_applied(m, working, target)

            # 5. Snapshot every N accepted iterations
            snap_label = f"iter-{i}-{'ok' if accepted else 'rejected'}"
            if accepted and (i % self._cfg.snapshot_every == 0):
                self._snapshots.capture(working, label=snap_label)

            # 6. Record iteration history
            current_target_div = self._divergence_engine.compute(
                working, target, mutation_count=total_applied
            )
            current_ref_div = self._divergence_engine.compute(working, reference)

            iterations.append(
                LoopIteration(
                    iteration=i,
                    target_divergence=current_target_div,
                    reference_divergence=current_ref_div,
                    mutations_applied=len(applied_mutations) if accepted else 0,
                    mutations_rejected=rejected_count,
                    accepted=accepted,
                    snapshot_label=snap_label,
                )
            )

        # Final divergence check
        final_target_div = self._divergence_engine.compute(
            working, target, mutation_count=total_applied
        )
        final_ref_div = self._divergence_engine.compute(working, reference)

        if not converged and final_target_div.composite <= self._cfg.convergence_threshold:
            converged = True

        return PPOLoopResult(
            final_graph=working,
            converged=converged,
            iterations=iterations,
            total_mutations_applied=total_applied,
            final_target_divergence=final_target_div.composite,
            final_reference_divergence=final_ref_div.composite,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def snapshots(self) -> SnapshotManager:
        """Access the snapshot manager to inspect versioned graph states."""
        return self._snapshots


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _deep_copy_graph(g: TemporalGraph) -> TemporalGraph:
    """Create a structural copy of *g* preserving node/edge state and UUIDs.

    We re-create the graph by iterating its nodes and edges rather than
    using :func:`copy.deepcopy` on the whole object (which would copy
    mutation logs we don't need).

    Original node UUIDs are preserved so that the diff algorithm — which
    matches edges by ``(source_id, target_id, kind)`` — correctly identifies
    structurally identical graphs as zero-divergence.  The same UUID-remap
    trick used by :class:`~tagbrain.temporal.snapshot.Snapshot` is applied.
    """
    new_graph = TemporalGraph()

    for node in g._nodes.values():
        current = node.current
        new_node = new_graph.add_node(
            kind=node.kind,
            label=node.label,
            data=dict(current.data) if current else {},
            status=current.status if current else NodeStatus.PENDING,
            tags=set(node.tags),
            metadata=dict(current.metadata) if current else None,
        )
        # Preserve the original UUID so that the diff algorithm — which
        # matches edges by (source_id, target_id, kind) — correctly identifies
        # structurally identical graphs as zero-divergence.  This is the same
        # internal UUID-remap pattern used by Snapshot.restore().
        original_id = node.id
        if new_node.id != original_id:
            del new_graph._nodes[new_node.id]
            del new_graph._adj[new_node.id]
            del new_graph._rev[new_node.id]
            new_node.id = original_id  # type: ignore[misc]
            new_graph._nodes[original_id] = new_node
            new_graph._adj[original_id] = set()
            new_graph._rev[original_id] = set()

    for edge in g._edges.values():
        if not edge.is_active:
            continue
        # Node IDs are preserved so we can use them directly
        if edge.source_id not in new_graph._nodes:
            continue
        if edge.target_id not in new_graph._nodes:
            continue
        new_graph.add_edge(
            source_id=edge.source_id,
            target_id=edge.target_id,
            kind=edge.kind,
            weight=edge.weight,
            metadata=dict(edge.metadata),
        )

    return new_graph
