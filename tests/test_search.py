from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1]))

from multihop.graph import KnowledgeGraph
from multihop.search import astar, bfs, zero_heuristic


def demo_graph():
    graph = KnowledgeGraph()
    graph.entity_types.update({"User:1": "User", "Movie:1": "Movie", "Genre:A": "Genre", "Movie:2": "Movie", "Year:2000": "Year"})
    graph.add_triple("User:1", "LIKES", "Movie:1")
    graph.add_triple("Movie:1", "HAS_GENRE", "Genre:A")
    graph.add_triple("Genre:A", "HAS_GENRE_REV", "Movie:2")
    graph.add_triple("Movie:2", "RELEASED_IN", "Year:2000")
    return graph


def test_two_to_four_hop_paths():
    graph = demo_graph()
    for pattern, answer in [
        (("LIKES", "HAS_GENRE"), "Genre:A"),
        (("LIKES", "HAS_GENRE", "HAS_GENRE_REV"), "Movie:2"),
        (("LIKES", "HAS_GENRE", "HAS_GENRE_REV", "RELEASED_IN"), "Year:2000"),
    ]:
        goal = lambda entity, _: entity == answer
        bfs_result = bfs(graph, "User:1", goal, len(pattern), 100, pattern)
        astar_result = astar(graph, "User:1", goal, zero_heuristic, len(pattern), 100, pattern)
        assert bfs_result.status == astar_result.status == "found"
        assert bfs_result.hops == astar_result.hops == len(pattern)


def test_no_solution_and_budget():
    graph = demo_graph()
    goal = lambda entity, _: entity == "Year:2099"
    assert bfs(graph, "User:1", goal, 4, 100).status == "no_solution"
    assert bfs(graph, "User:1", goal, 4, 0).status == "expansion_budget_exhausted"


def test_time_budget_status():
    graph = demo_graph()
    goal = lambda entity, _: entity == "Year:2099"
    assert bfs(graph, "User:1", goal, 4, 100, time_budget_ms=0).status == "time_budget_exhausted"


def test_same_entity_relation_stage_is_not_merged():
    graph = demo_graph()
    graph.add_triple("Genre:A", "HAS_GENRE_REV", "Genre:A")
    goal = lambda entity, path: len(path) == 3 and entity == "Genre:A"
    result = bfs(graph, "User:1", goal, 3, 100, ("LIKES", "HAS_GENRE", "HAS_GENRE_REV"))
    assert result.status == "found" and result.hops == 3
