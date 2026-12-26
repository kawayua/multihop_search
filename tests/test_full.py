from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1]))

from multihop.dataset import make_full_splits
from multihop.evaluate import run_question, validate_path
from multihop.expert_rules import check_candidate
from multihop.ga_optimize import normalize, optimize_ga
from multihop.graph import KnowledgeGraph
from multihop.mcts import mcts
from multihop.path_value_model import PathValueModel
from multihop.search import State, astar, bfs, exact_relation_heuristic, zero_heuristic


def small_graph():
    graph = KnowledgeGraph()
    for entity, kind in {"User:1": "User", "Movie:1": "Movie", "Genre:A": "Genre",
                         "Movie:2": "Movie", "Year:2000": "Year", "Movie:dead": "Movie"}.items():
        graph.entity_types[entity] = kind
    graph.add_triple("User:1", "LIKES", "Movie:1")
    graph.add_triple("Movie:1", "HAS_GENRE", "Genre:A", add_inverse=True)
    graph.add_triple("Genre:A", "HAS_GENRE_REV", "Movie:2")
    graph.add_triple("Movie:2", "RELEASED_IN", "Year:2000", add_inverse=True)
    graph.add_triple("User:1", "LIKES", "Movie:dead")
    return graph


def question3():
    return {"id": "q", "start": "User:1", "question": "test", "relation_pattern": ["LIKES", "HAS_GENRE", "HAS_GENRE_REV"],
            "target_type": "Movie", "expected_hops": 3, "max_hops": 3, "answers": ["Movie:2"],
            "gold_path": [["User:1", "LIKES", "Movie:1"], ["Movie:1", "HAS_GENRE", "Genre:A"], ["Genre:A", "HAS_GENRE_REV", "Movie:2"]],
            "label": 1, "category": "positive"}


def test_astar_dead_end_pruning_changes_order_and_preserves_answer():
    graph = small_graph()
    q = question3()
    goal = lambda entity, path: entity in q["answers"] and len(path) == 3
    heuristic = exact_relation_heuristic(graph, tuple(q["relation_pattern"]), "Movie")
    result = astar(graph, q["start"], goal, heuristic, 3, 100, tuple(q["relation_pattern"]))
    assert result.status == "found" and result.answer == "Movie:2"
    assert result.rejected >= 1


def test_bfs_and_zero_astar_same_shortest_length():
    graph = small_graph()
    q = question3()
    goal = lambda entity, path: entity in q["answers"] and len(path) == 3
    assert bfs(graph, q["start"], goal, 3, 100, tuple(q["relation_pattern"])).hops == astar(
        graph, q["start"], goal, zero_heuristic, 3, 100, tuple(q["relation_pattern"])).hops


def test_mcts_returns_only_graph_valid_path():
    graph = small_graph(); q = question3()
    result = mcts(graph, q["start"], lambda entity, path: entity in q["answers"] and len(path) == 3,
                  tuple(q["relation_pattern"]), 3, iterations=100, seed=7)
    assert result["status"] == "found"
    from types import SimpleNamespace
    assert validate_path(graph, q, result)


def test_expert_rule_explains_cycle_and_ga_is_reproducible():
    graph = small_graph()
    state = State("Genre:A", (("User:1", "LIKES", "Movie:1"), ("Movie:1", "HAS_GENRE", "Genre:A")))
    decision = check_candidate(graph, state, "HAS_GENRE_REV", "Movie:1", ("LIKES", "HAS_GENRE", "HAS_GENRE_REV"), "Movie")
    assert "repeated_entity_cycle" in decision.reasons
    samples = [{"features": [1, 0, 1], "label": 1}, {"features": [0, 1, 0], "label": 0}]
    assert optimize_ga(samples, seed=5, generations=4) == optimize_ga(samples, seed=5, generations=4)
    assert sum(normalize((0.1, 0.2, 0.7)).as_tuple()) == 1.0


def test_mcts_budget_exhaustion_is_not_no_solution():
    graph = small_graph(); q = question3()
    result = mcts(graph, q["start"], lambda entity, path: entity in q["answers"] and len(path) == 3,
                  tuple(q["relation_pattern"]), 3, iterations=1, seed=1, target_type="Movie")
    assert result["status"] in {"found", "budget_exhausted"}


def test_sharded_evaluation_resume_and_merge(tmp_path, monkeypatch):
    import json
    import pytest
    from multihop import evaluate
    from run import merge_shards

    monkeypatch.setattr(evaluate, "_plot_full", lambda *args: None)
    graph = small_graph()
    splits = {"train": [], "valid": [], "test": [question3()]}
    prepared = (PathValueModel(), {"weights": [0.65, 0.2, 0.15]}, {})
    directories = [tmp_path / f"shard_{i}" for i in range(10)]
    for i, directory in enumerate(directories):
        evaluate.evaluate_full(graph, splits, directory, repeats=1, budget=100,
                               mcts_iterations=10, shard_index=i, shard_count=10,
                               prepared_models=prepared)
    rows = merge_shards(directories, splits["test"], 1)
    assert len(rows) == 10
    assert isinstance(rows[0]["answer_hit"], bool)
    assert isinstance(rows[0]["elapsed_ms"], (int, float))
    checkpoint = directories[0] / "records.jsonl"
    original = checkpoint.read_text(encoding="utf-8").splitlines()
    checkpoint.write_text("\n".join(original[:-1]) + '\n{"truncated":', encoding="utf-8")
    calls = []
    real_run = evaluate.run_question

    def counted(*args, **kwargs):
        calls.append(args[2])
        return real_run(*args, **kwargs)

    monkeypatch.setattr(evaluate, "run_question", counted)
    evaluate.evaluate_full(graph, splits, directories[0], repeats=1, budget=100,
                           mcts_iterations=10, shard_index=0, shard_count=10,
                           prepared_models=prepared, resume=True)
    assert calls == ["llm_hybrid"]
    assert len(merge_shards(directories, splits["test"], 1)) == 10
    with checkpoint.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        merge_shards(directories, splits["test"], 1)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate.evaluate_full(graph, splits, directories[0], repeats=1,
                               shard_index=0, shard_count=10, prepared_models=prepared, resume=True)


def test_classifier_outputs_probability():
    model = PathValueModel()
    model.fit([([1.0, 1.0], 1), ([0.0, 0.0], 0)], epochs=50)
    assert 0 <= model.predict([1.0, 1.0]) <= 1
