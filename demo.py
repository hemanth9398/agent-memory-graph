#!/usr/bin/env python3
"""End-to-end demonstration of the graph-brain update loop.

Wires together all four phases:

  Phase 1 — GraphSeedGenerator   : question → seed graph (v0)
  Phase 2 — GraphPPOLoop         : iterative mutation toward a target
  Phase 3 — NodeClusterUpdater   : SOM-style self-organisation after each pass
  Phase 4 — GraphOutputExtractor : extract reasoning trace from final graph

Usage
-----
  python demo.py

Or with a custom question:

  python demo.py "Explain how backpropagation works in neural networks"

The demo uses only the built-in zero-dependency modules (no LLM, no
external embeddings), so it runs anywhere Python 3.11+ is available.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

# Ensure the package source is importable when running from the repo root
_src = Path(__file__).resolve().parent / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from tagbrain.agents.seed_generator import GraphSeedGenerator, SeedConfig
from tagbrain.agents.ppo_loop import GraphPPOLoop, PPOConfig
from tagbrain.agents.output_extractor import GraphOutputExtractor
from tagbrain.optimization.cluster import NodeClusterUpdater, ClusterConfig
from tagbrain.core.node import NodeKind, NodeStatus
from tagbrain.core.edge import EdgeKind, EdgeWeight
from tagbrain.core.graph import TemporalGraph


# ---------------------------------------------------------------------------
# Default demo question
# ---------------------------------------------------------------------------

DEFAULT_QUESTION = (
    "How does the attention mechanism work in transformer neural networks "
    "and what role does self-attention play in learning contextual embeddings?"
)


# ---------------------------------------------------------------------------
# Helper: build a richer target graph from the seed
# ---------------------------------------------------------------------------


def _build_target_from_seed(seed_result, question: str) -> TemporalGraph:
    """Build a target graph that extends the seed with COMPLETED statuses.

    In a real system this target would come from an LLM, a task spec, or
    another oracle.  Here we simulate a "desired answer graph" by:

    1. Copying all seed nodes with COMPLETED status (the ideal end-state).
    2. Adding a CHECKPOINT node representing the final answer.
    3. Wiring the top-3 concept nodes to the checkpoint via DEPENDENCY edges.
    """
    from tagbrain.agents.ppo_loop import _deep_copy_graph
    from tagbrain.core.node import NodeStatus, NodeKind
    from tagbrain.core.edge import EdgeKind, EdgeWeight

    target = _deep_copy_graph(seed_result.graph)

    # Evolve all IDEA_STATE nodes to COMPLETED
    for node in list(target._nodes.values()):
        if node.kind == NodeKind.IDEA_STATE:
            current = node.current
            target.evolve_node(
                node_id=node.id,
                data=dict(current.data) if current else {},
                status=NodeStatus.COMPLETED,
            )

    # Add a final CHECKPOINT node
    checkpoint = target.add_node(
        kind=NodeKind.CHECKPOINT,
        label="Final answer synthesised",
        data={"question": question[:80], "role": "final_output"},
        status=NodeStatus.PENDING,
        tags={"checkpoint", "output"},
    )

    # Wire the top concept nodes (by rank) to the checkpoint via DEPENDENCY
    concept_ids = seed_result.concept_node_ids[:3]
    for cid in concept_ids:
        # Find the corresponding node in the target by original position
        # (the deep-copy preserves labels so we match by label)
        src_node = seed_result.graph.get_node(cid)
        if src_node is None:
            continue
        matching = [
            n for n in target._nodes.values()
            if n.label == src_node.label and n.kind == NodeKind.IDEA_STATE
        ]
        if matching:
            target.add_edge(
                source_id=matching[0].id,
                target_id=checkpoint.id,
                kind=EdgeKind.DEPENDENCY,
                weight=EdgeWeight(structural=1.0, semantic=0.8, confidence=0.9),
            )

    return target


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------


def run_demo(question: str) -> None:
    """Run the full Phase 1–4 pipeline on *question* and print results."""

    sep = "─" * 65

    print(sep)
    print("  GRAPH-BRAIN UPDATE LOOP — END-TO-END DEMO")
    print(sep)
    print(f"\nQuestion:\n  {textwrap.fill(question, width=63, subsequent_indent='  ')}\n")

    # ------------------------------------------------------------------
    # Phase 1 — Seed graph generation
    # ------------------------------------------------------------------

    print(f"{sep}\n  PHASE 1 — Seed Graph Generation\n{sep}")
    generator = GraphSeedGenerator(
        config=SeedConfig(max_concepts=8, cooccurrence_window=4)
    )
    seed_result = generator.generate(question)
    g = seed_result.graph

    print(f"  Seed graph:  {g.node_count} nodes,  {g.edge_count} edges")
    print(f"  Root node:   \"{seed_result.graph.get_node(seed_result.root_node_id).label[:60]}\"")
    print(f"  Top concepts (up to 5):")
    for token in seed_result.concept_tokens[:5]:
        print(f"    • {token}")
    print()

    # ------------------------------------------------------------------
    # Phase 1b — Build a target graph (simulated oracle)
    # ------------------------------------------------------------------

    target_graph = _build_target_from_seed(seed_result, question)
    print(f"  Target graph: {target_graph.node_count} nodes, {target_graph.edge_count} edges\n")

    # ------------------------------------------------------------------
    # Phase 2 — PPO-style graph update loop
    # ------------------------------------------------------------------

    print(f"{sep}\n  PHASE 2 — PPO-Style Graph Update Loop\n{sep}")

    ppo_config = PPOConfig(
        max_iterations=30,
        convergence_threshold=0.05,
        kl_clip=0.6,
        snapshot_every=5,
    )
    ppo = GraphPPOLoop(config=ppo_config)
    ppo_result = ppo.run(
        current=seed_result.graph,
        target=target_graph,
    )

    print(f"  Converged:               {ppo_result.converged}")
    print(f"  Iterations run:          {len(ppo_result.iterations)}")
    print(f"  Total mutations applied: {ppo_result.total_mutations_applied}")
    print(f"  Final target divergence: {ppo_result.final_target_divergence:.4f}")
    print(f"  Final KL (vs v0):        {ppo_result.final_reference_divergence:.4f}")
    print()

    # Convergence history (last 10 iterations)
    tail = ppo_result.iterations[-10:]
    if tail:
        print("  Convergence tail (last ≤10 iterations):")
        print(f"  {'Iter':>4}  {'TargetDiv':>9}  {'KL(v0)':>8}  {'Applied':>7}  {'Status':>8}")
        for it in tail:
            status = "ACCEPTED" if it.accepted else "REJECTED"
            print(
                f"  {it.iteration:>4}  "
                f"{it.target_divergence.composite:>9.4f}  "
                f"{it.reference_divergence.composite:>8.4f}  "
                f"{it.mutations_applied:>7}  "
                f"{status:>8}"
            )
    print()

    # ------------------------------------------------------------------
    # Phase 3 — SOM clustering pass on the final graph
    # ------------------------------------------------------------------

    print(f"{sep}\n  PHASE 3 — SOM Node Clustering\n{sep}")

    cluster_cfg = ClusterConfig(
        high_threshold=0.70,
        low_threshold=0.30,
        learning_rate=0.15,
        max_new_edges_per_step=15,
    )
    updater = NodeClusterUpdater(config=cluster_cfg)
    cluster_result = updater.update(ppo_result.final_graph)

    final_graph = ppo_result.final_graph
    print(f"  Post-clustering graph:  {final_graph.node_count} nodes, {final_graph.edge_count} edges")
    print(f"  Edges strengthened:     {cluster_result.edges_strengthened}")
    print(f"  New SIMILARITY edges:   {cluster_result.edges_created}")
    print(f"  Edges weakened:         {cluster_result.edges_weakened}")
    print(f"  Edges pruned:           {cluster_result.edges_pruned}")
    print()

    # ------------------------------------------------------------------
    # Phase 4 — Output extraction
    # ------------------------------------------------------------------

    print(f"{sep}\n  PHASE 4 — Graph Output Extraction\n{sep}")

    extractor = GraphOutputExtractor(top_k=5)
    extraction = extractor.extract(final_graph)

    print(f"  Graph stats:")
    s = extraction.graph_stats
    print(f"    Active nodes:   {s.active_nodes} (concept: {s.concept_nodes}, task: {s.task_nodes})")
    print(f"    Active edges:   {s.active_edges}")
    print(f"    Mutations logged: {s.mutation_count}")
    print()

    print(f"  Top concepts (ranked by influence):")
    for rank, c in enumerate(extraction.top_concepts, 1):
        print(f"    {rank}. \"{c.label}\"  (score: {c.score:.3f})")
    print()

    print(f"  Reasoning trace ({len(extraction.critical_path)} steps):")
    for step in extraction.critical_path:
        arrow = f" --[{step.edge_to_next_kind}|{step.edge_to_next_weight:.3f}]--> " if step.edge_to_next_kind else ""
        print(f"    [{step.node_kind}] \"{step.node_label[:50]}\"{arrow}")
    print()

    print(f"  Answer summary:")
    print(f"  {textwrap.fill(extraction.answer_summary, width=63, subsequent_indent='  ')}")
    print()

    # ------------------------------------------------------------------
    # Snapshot summary
    # ------------------------------------------------------------------

    print(f"{sep}\n  VERSION HISTORY (snapshots)\n{sep}")
    snaps = ppo.snapshots._snapshots
    print(f"  {len(snaps)} snapshots captured during the update loop.")
    for snap in snaps[:5]:
        print(f"    [{snap.timeline_index:>4} mutations] {snap.label}")
    if len(snaps) > 5:
        print(f"    ... and {len(snaps) - 5} more")
    print()

    print(sep)
    print("  Demo complete.")
    print(sep)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip() if len(sys.argv) > 1 else DEFAULT_QUESTION
    run_demo(question)
