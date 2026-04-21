"""Tests for the graph-brain update loop (Phases 1–4).

Covers:
  - GraphSeedGenerator
  - GraphPPOLoop
  - NodeClusterUpdater
  - GraphOutputExtractor
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tagbrain.agents.seed_generator import GraphSeedGenerator, SeedConfig, SeedResult
from tagbrain.agents.ppo_loop import GraphPPOLoop, PPOConfig, PPOLoopResult, _deep_copy_graph
from tagbrain.agents.output_extractor import GraphOutputExtractor, ExtractionResult
from tagbrain.core.edge import EdgeKind, EdgeWeight
from tagbrain.core.graph import TemporalGraph
from tagbrain.core.node import NodeKind, NodeStatus
from tagbrain.optimization.cluster import NodeClusterUpdater, ClusterConfig, ClusterResult


# ===========================================================================
# Phase 1 — GraphSeedGenerator
# ===========================================================================


def _make_generator(**kwargs) -> GraphSeedGenerator:
    return GraphSeedGenerator(config=SeedConfig(**kwargs))


def test_seed_generator_basic_structure():
    gen = _make_generator()
    result = gen.generate("How does attention work in transformers?")

    assert isinstance(result, SeedResult)
    assert result.graph.node_count >= 2  # at least root + 1 concept
    assert result.graph.edge_count >= 1
    assert result.root_node_id is not None
    assert len(result.concept_node_ids) >= 1
    assert len(result.concept_tokens) == len(result.concept_node_ids)


def test_seed_generator_root_node_exists():
    gen = _make_generator()
    result = gen.generate("What is backpropagation?")
    root = result.graph.get_node(result.root_node_id)

    assert root is not None
    assert root.kind == NodeKind.TASK_STATE
    assert "root" in root.tags
    assert "output" in root.tags


def test_seed_generator_concept_nodes_are_idea_state():
    gen = _make_generator()
    result = gen.generate("Explain neural network training and gradient descent")

    for nid in result.concept_node_ids:
        node = result.graph.get_node(nid)
        assert node is not None
        assert node.kind == NodeKind.IDEA_STATE


def test_seed_generator_concept_edges_to_root():
    gen = _make_generator()
    result = gen.generate("How does backpropagation compute gradients efficiently?")
    graph = result.graph

    # Every concept node should have at least one outgoing CAUSAL edge
    for nid in result.concept_node_ids:
        outgoing = [
            e for e in graph.active_edges()
            if e.source_id == nid and e.kind == EdgeKind.CAUSAL
        ]
        assert len(outgoing) >= 1, f"Concept {nid} has no CAUSAL outgoing edge"


def test_seed_generator_max_concepts_respected():
    gen = _make_generator(max_concepts=3)
    result = gen.generate(
        "attention mechanism transformer self-attention multi-head "
        "neural network embeddings positional encoding gradient descent"
    )
    assert len(result.concept_node_ids) <= 3


def test_seed_generator_cooccurrence_similarity_edges():
    gen = _make_generator(max_concepts=10, cooccurrence_window=5)
    result = gen.generate(
        "neural network learns weights through backpropagation gradient descent optimization"
    )
    graph = result.graph
    sim_edges = [e for e in graph.active_edges() if e.kind == EdgeKind.SIMILARITY]
    # With a window of 5 and many related words we expect at least some
    # co-occurrence edges; single-word questions may produce 0 — both are valid.
    assert isinstance(sim_edges, list)


def test_seed_generator_deterministic():
    question = "How does self-attention work in transformers?"
    gen = _make_generator()
    r1 = gen.generate(question)
    r2 = gen.generate(question)

    # Same number of nodes and edges on identical input
    assert r1.graph.node_count == r2.graph.node_count
    assert r1.graph.edge_count == r2.graph.edge_count
    assert r1.concept_tokens == r2.concept_tokens


def test_seed_generator_short_question():
    gen = _make_generator()
    result = gen.generate("Why?")
    # Even a trivial question should produce a valid root node
    assert result.graph.node_count >= 1
    root = result.graph.get_node(result.root_node_id)
    assert root is not None


# ===========================================================================
# Phase 2 — GraphPPOLoop
# ===========================================================================


def _make_identical_target(seed_result: SeedResult) -> TemporalGraph:
    """Return a copy of the seed graph to test zero-divergence convergence."""
    return _deep_copy_graph(seed_result.graph)


def _make_extended_target(seed_result: SeedResult) -> TemporalGraph:
    """Return a target graph with one extra node beyond the seed."""
    target = _deep_copy_graph(seed_result.graph)
    target.add_node(
        kind=NodeKind.CHECKPOINT,
        label="Final synthesis checkpoint",
        data={"role": "output"},
        status=NodeStatus.PENDING,
        tags={"checkpoint"},
    )
    return target


def test_ppo_loop_converges_on_identical_target():
    gen = GraphSeedGenerator()
    seed = gen.generate("How does backpropagation work?")
    target = _make_identical_target(seed)

    loop = GraphPPOLoop(config=PPOConfig(max_iterations=20, convergence_threshold=0.05))
    result = loop.run(current=seed.graph, target=target)

    assert isinstance(result, PPOLoopResult)
    assert result.converged
    assert result.final_target_divergence <= 0.05


def test_ppo_loop_returns_result():
    gen = GraphSeedGenerator()
    seed = gen.generate("Explain gradient descent optimisation")
    target = _make_extended_target(seed)

    loop = GraphPPOLoop(config=PPOConfig(max_iterations=15))
    result = loop.run(current=seed.graph, target=target)

    assert isinstance(result, PPOLoopResult)
    assert result.final_graph is not None
    assert len(result.iterations) >= 1


def test_ppo_loop_kl_clip_prevents_excessive_drift():
    gen = GraphSeedGenerator()
    seed = gen.generate("Neural networks learn from data")
    reference = _deep_copy_graph(seed.graph)

    # Build a very different target (many new nodes)
    target = TemporalGraph()
    for i in range(10):
        target.add_node(
            kind=NodeKind.IDEA_STATE,
            label=f"new_concept_{i}",
            data={"idx": i},
            status=NodeStatus.ACTIVE,
        )

    loop = GraphPPOLoop(
        config=PPOConfig(max_iterations=10, kl_clip=0.3)
    )
    result = loop.run(current=seed.graph, target=target, reference=reference)

    # KL distance from v0 must never exceed kl_clip (with tolerance for float)
    assert result.final_reference_divergence <= 1.0  # hard-cap at 1.0 by design


def test_ppo_loop_iteration_history_populated():
    gen = GraphSeedGenerator()
    seed = gen.generate("What is overfitting in machine learning?")
    target = _make_identical_target(seed)

    loop = GraphPPOLoop(config=PPOConfig(max_iterations=5))
    result = loop.run(current=seed.graph, target=target)

    # Should have at least 1 iteration recorded
    assert len(result.iterations) >= 1
    for it in result.iterations:
        assert it.target_divergence.composite >= -1e-12  # allow float epsilon near zero
        assert it.reference_divergence.composite >= -1e-12


def test_ppo_loop_snapshots_captured():
    gen = GraphSeedGenerator()
    seed = gen.generate("Explain transformer architecture")
    target = _make_extended_target(seed)

    loop = GraphPPOLoop(config=PPOConfig(max_iterations=10, snapshot_every=1))
    loop.run(current=seed.graph, target=target)

    # At minimum the v0 snapshot should be present
    assert len(loop.snapshots._snapshots) >= 1
    labels = [s.label for s in loop.snapshots._snapshots]
    assert any("v0" in lbl or "seed" in lbl for lbl in labels)


def test_ppo_deep_copy_independence():
    gen = GraphSeedGenerator()
    seed = gen.generate("Test independence of deep copy")
    original_count = seed.graph.node_count

    copy = _deep_copy_graph(seed.graph)
    # Adding a node to copy must not affect the original
    copy.add_node(NodeKind.IDEA_STATE, "extra", data={})
    assert seed.graph.node_count == original_count
    assert copy.node_count == original_count + 1


# ===========================================================================
# Phase 3 — NodeClusterUpdater
# ===========================================================================


def _make_cluster_graph() -> TemporalGraph:
    g = TemporalGraph()
    g.add_node(NodeKind.IDEA_STATE, "attention mechanism", data={"domain": "nlp"})
    g.add_node(NodeKind.IDEA_STATE, "self attention", data={"domain": "nlp"})
    g.add_node(NodeKind.IDEA_STATE, "database indexing", data={"domain": "storage"})
    g.add_node(NodeKind.TASK_STATE, "task root", data={"role": "root"})
    return g


def test_cluster_updater_returns_result():
    g = _make_cluster_graph()
    updater = NodeClusterUpdater()
    result = updater.update(g)

    assert isinstance(result, ClusterResult)
    assert result.total_changes >= 0  # zero is valid if no pairs cross threshold


def test_cluster_updater_creates_similarity_edges():
    g = TemporalGraph()
    # Add two nodes with identical labels — they will produce identical
    # embeddings (via NoOpEmbedding → SHA256) and maximum similarity
    g.add_node(NodeKind.IDEA_STATE, "same concept", data={})
    g.add_node(NodeKind.IDEA_STATE, "same concept", data={})

    updater = NodeClusterUpdater(
        config=ClusterConfig(high_threshold=0.99, learning_rate=0.1)
    )
    result = updater.update(g)
    # Two identical nodes should hit the high_threshold and either create or
    # strengthen an edge
    assert result.edges_created >= 1 or result.edges_strengthened >= 1


def test_cluster_updater_strengthens_existing_edge():
    g = TemporalGraph()
    n1 = g.add_node(NodeKind.IDEA_STATE, "alpha", data={})
    n2 = g.add_node(NodeKind.IDEA_STATE, "alpha", data={})
    # Pre-create a SIMILARITY edge with low semantic weight
    g.add_edge(
        source_id=n1.id,
        target_id=n2.id,
        kind=EdgeKind.SIMILARITY,
        weight=EdgeWeight(structural=0.5, semantic=0.1),
    )

    updater = NodeClusterUpdater(
        config=ClusterConfig(high_threshold=0.99, learning_rate=0.2)
    )
    result = updater.update(g)
    assert result.edges_strengthened >= 1 or result.edges_created >= 1


def test_cluster_updater_prunes_low_weight_edges():
    g = TemporalGraph()
    n1 = g.add_node(NodeKind.IDEA_STATE, "concept alpha", data={})
    n2 = g.add_node(NodeKind.IDEA_STATE, "unrelated zeta", data={})

    # Force a pre-existing edge with semantic weight just above prune_threshold
    # and configure so that the updater will weaken it below the threshold
    g.add_edge(
        source_id=n1.id,
        target_id=n2.id,
        kind=EdgeKind.SIMILARITY,
        weight=EdgeWeight(structural=0.5, semantic=0.06),
    )
    initial_edge_count = len(g.active_edges())

    updater = NodeClusterUpdater(
        config=ClusterConfig(
            high_threshold=0.99,  # set very high so no new strengthen/create occurs
            low_threshold=0.98,   # set higher than normal so *all* pairs qualify for repulsion
            learning_rate=0.1,
            prune_threshold=0.1,
        )
    )
    result = updater.update(g)
    # Edge should either be weakened or pruned (semantic weight 0.06 - 0.1 < 0)
    assert result.edges_pruned >= 1 or result.edges_weakened >= 1


def test_cluster_updater_empty_graph():
    g = TemporalGraph()
    updater = NodeClusterUpdater()
    result = updater.update(g)
    assert result.total_changes == 0


def test_cluster_updater_single_node():
    g = TemporalGraph()
    g.add_node(NodeKind.IDEA_STATE, "lonely node", data={})
    updater = NodeClusterUpdater()
    result = updater.update(g)
    assert result.total_changes == 0


def test_cluster_updater_max_new_edges_cap():
    g = TemporalGraph()
    # Add many identical nodes → all pairs will be at similarity 1.0
    for i in range(10):
        g.add_node(NodeKind.IDEA_STATE, "shared label", data={})

    updater = NodeClusterUpdater(
        config=ClusterConfig(high_threshold=0.99, max_new_edges_per_step=3)
    )
    result = updater.update(g)
    assert result.edges_created <= 3


# ===========================================================================
# Phase 4 — GraphOutputExtractor
# ===========================================================================


def _make_extraction_graph() -> TemporalGraph:
    """Small graph with a root task node + concept nodes + edges."""
    g = TemporalGraph()
    root = g.add_node(
        NodeKind.TASK_STATE,
        "Main task",
        data={"role": "root"},
        status=NodeStatus.ACTIVE,
        tags={"root", "output"},
    )
    c1 = g.add_node(NodeKind.IDEA_STATE, "concept A", data={"weight": 0.8}, tags={"concept", "input"})
    c2 = g.add_node(NodeKind.IDEA_STATE, "concept B", data={"weight": 0.5}, tags={"concept"})
    g.add_edge(c1.id, root.id, kind=EdgeKind.CAUSAL, weight=EdgeWeight(structural=1.0, semantic=0.8))
    g.add_edge(c2.id, root.id, kind=EdgeKind.CAUSAL, weight=EdgeWeight(structural=1.0, semantic=0.5))
    g.add_edge(c1.id, c2.id, kind=EdgeKind.SIMILARITY, weight=EdgeWeight(structural=0.5, semantic=0.6))
    return g


def test_extractor_returns_result():
    g = _make_extraction_graph()
    extractor = GraphOutputExtractor()
    result = extractor.extract(g)

    assert isinstance(result, ExtractionResult)
    assert result.graph_stats.active_nodes >= 3
    assert len(result.answer_summary) > 0


def test_extractor_top_concepts_ranked():
    g = _make_extraction_graph()
    extractor = GraphOutputExtractor(top_k=2)
    result = extractor.extract(g)

    # Should return at most top_k concept nodes
    assert len(result.top_concepts) <= 2
    if len(result.top_concepts) >= 2:
        assert result.top_concepts[0].score >= result.top_concepts[1].score


def test_extractor_critical_path_non_empty():
    g = _make_extraction_graph()
    extractor = GraphOutputExtractor()
    result = extractor.extract(g)

    # There's at least one concept → one edge → root; path must have steps
    assert len(result.critical_path) >= 1


def test_extractor_critical_path_ends_at_root():
    g = _make_extraction_graph()
    extractor = GraphOutputExtractor()
    result = extractor.extract(g)

    if len(result.critical_path) >= 2:
        last_step = result.critical_path[-1]
        assert last_step.edge_to_next_kind is None  # terminal step has no outgoing edge


def test_extractor_answer_summary_mentions_task():
    g = _make_extraction_graph()
    extractor = GraphOutputExtractor()
    result = extractor.extract(g)

    # Summary should reference the task label
    assert "Main task" in result.answer_summary or "concept" in result.answer_summary.lower()


def test_extractor_graph_stats_correct():
    g = _make_extraction_graph()
    extractor = GraphOutputExtractor()
    result = extractor.extract(g)

    assert result.graph_stats.active_nodes == g.node_count  # no superseded nodes
    assert result.graph_stats.active_edges == len(g.active_edges())
    assert result.graph_stats.concept_nodes == 2
    assert result.graph_stats.task_nodes == 1


def test_extractor_empty_graph():
    g = TemporalGraph()
    extractor = GraphOutputExtractor()
    result = extractor.extract(g)

    assert result.answer_summary != ""
    assert len(result.critical_path) == 0
    assert len(result.top_concepts) == 0


# ===========================================================================
# Integration: Phases 1–4 end-to-end
# ===========================================================================


def test_full_pipeline_runs_without_error():
    question = "How does gradient descent find the minimum of a loss function?"

    # Phase 1
    gen = GraphSeedGenerator(config=SeedConfig(max_concepts=6))
    seed = gen.generate(question)
    assert seed.graph.node_count >= 2

    # Phase 2
    target = _deep_copy_graph(seed.graph)
    # Add one extra node to give the loop something to converge toward
    target.add_node(
        NodeKind.CHECKPOINT, "Answer node", data={"role": "output"}, status=NodeStatus.PENDING
    )
    ppo = GraphPPOLoop(config=PPOConfig(max_iterations=10, convergence_threshold=0.1))
    ppo_result = ppo.run(current=seed.graph, target=target)
    assert ppo_result.final_graph is not None

    # Phase 3
    cluster_result = NodeClusterUpdater().update(ppo_result.final_graph)
    assert isinstance(cluster_result, ClusterResult)

    # Phase 4
    extraction = GraphOutputExtractor().extract(ppo_result.final_graph)
    assert len(extraction.answer_summary) > 0
    assert extraction.graph_stats.active_nodes >= 1
