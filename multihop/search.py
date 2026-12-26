from __future__ import annotations

import heapq
import time
from collections import deque
from dataclasses import dataclass
from itertools import count
from typing import Callable

from .graph import KnowledgeGraph


@dataclass(frozen=True)
class State:
    entity: str
    path: tuple[tuple[str, str, str], ...]


@dataclass
class SearchResult:
    status: str
    answer: str | None
    path: list[tuple[str, str, str]]
    expansions: int
    elapsed_ms: float
    hops: int
    steps: int = 0
    generated: int = 0
    rejected: int = 0
    trace: list[dict] | None = None

    def as_dict(self) -> dict:
        return {"status": self.status, "answer": self.answer, "path": [list(e) for e in self.path],
                "hops": self.hops, "expansions": self.expansions, "steps": self.steps,
                "generated": self.generated, "rejected": self.rejected,
                "elapsed_ms": round(self.elapsed_ms, 4), "trace": self.trace or []}


Goal = Callable[[str, tuple[tuple[str, str, str], ...]], bool]


def _search(graph: KnowledgeGraph, start: str, goal: Goal, max_hops: int, budget: int,
            priority: Callable[[State], tuple[float, ...]], relation_pattern: tuple[str, ...] | None = None,
            candidate_score: Callable[[State, str, str], tuple[bool, float, str | None]] | None = None,
            trace_limit: int = 500, time_budget_ms: float | None = None) -> SearchResult:
    started = time.perf_counter()
    serial = count()
    initial = State(start, ())
    frontier: list[tuple[tuple[float, ...], int, State]] = [(priority(initial), next(serial), initial)]
    seen: set[tuple[str, int, frozenset[str]]] = {(start, 0, frozenset({start}))}
    expansions = generated = rejected = steps = 0
    trace: list[dict] = []
    while frontier:
        if time_budget_ms is not None and (time.perf_counter() - started) * 1000 >= time_budget_ms:
            return _result("time_budget_exhausted", initial, expansions, started, steps, generated, rejected, trace)
        _, _, state = heapq.heappop(frontier)
        steps += 1
        if goal(state.entity, state.path):
            return _result("found", state, expansions, started, steps, generated, rejected, trace)
        if len(state.path) >= max_hops:
            continue
        if expansions >= budget:
            return _result("expansion_budget_exhausted", state, expansions, started, steps, generated, rejected, trace)
        expansions += 1
        for relation, neighbor in graph.neighbors(state.entity):
            if relation_pattern and (len(state.path) >= len(relation_pattern) or relation != relation_pattern[len(state.path)]):
                continue
            generated += 1
            next_path = state.path + ((state.entity, relation, neighbor),)
            child = State(neighbor, next_path)
            allowed, score, reason = candidate_score(state, relation, neighbor) if candidate_score else (True, 0.0, None)
            if not allowed:
                rejected += 1
                if len(trace) < trace_limit:
                    trace.append({"event": "rejected", "entity": neighbor, "relation": relation, "reason": reason})
                continue
            visited = frozenset(edge[0] for edge in next_path) | {neighbor}
            key = (neighbor, len(next_path), visited)
            if key in seen:
                continue
            seen.add(key)
            rank = priority(child)
            if rank and rank[0] == float("inf"):
                rejected += 1
                if len(trace) < trace_limit:
                    trace.append({"event": "rejected", "entity": neighbor, "relation": relation,
                                  "reason": "no_legal_completion_to_target"})
                continue
            if score:
                rank = rank + (-score,)
            heapq.heappush(frontier, (rank, next(serial), child))
            if len(trace) < trace_limit:
                trace.append({"event": "expanded_candidate", "entity": neighbor, "relation": relation,
                              "priority": list(rank), "source": reason or "search"})
    return _result("no_solution", initial, expansions, started, steps, generated, rejected, trace)


def _result(status: str, state: State, expansions: int, started: float, steps: int = 0,
            generated: int = 0, rejected: int = 0, trace: list[dict] | None = None) -> SearchResult:
    return SearchResult(status, state.entity if status == "found" else None, list(state.path), expansions,
                        (time.perf_counter() - started) * 1000, len(state.path), steps, generated, rejected, trace)


def bfs(graph: KnowledgeGraph, start: str, goal: Goal, max_hops: int = 4, budget: int = 100_000,
        relation_pattern: tuple[str, ...] | None = None, time_budget_ms: float | None = None, **kwargs) -> SearchResult:
    return _search(graph, start, goal, max_hops, budget, lambda state: (len(state.path),), relation_pattern,
                   time_budget_ms=time_budget_ms, **kwargs)


def astar(graph: KnowledgeGraph, start: str, goal: Goal, heuristic: Callable[[State], float],
          max_hops: int = 4, budget: int = 100_000, relation_pattern: tuple[str, ...] | None = None,
          tie_break: Callable[[State], float] | None = None, candidate_score=None,
          time_budget_ms: float | None = None, **kwargs) -> SearchResult:
    def priority(state: State) -> tuple[float, ...]:
        h = heuristic(state)
        potential = tie_break(state) if tie_break else 0.0
        return (len(state.path) + h, -potential)
    return _search(graph, start, goal, max_hops, budget, priority, relation_pattern,
                   candidate_score=candidate_score, time_budget_ms=time_budget_ms, **kwargs)


def zero_heuristic(_: State) -> float:
    return 0.0


def _reachable_completions(graph: KnowledgeGraph, entity: str, remaining: tuple[str, ...], target_type: str | None,
                           no_repeat: bool = False, visited: frozenset[str] = frozenset()) -> int:
    states = [(entity, visited | {entity})]
    for relation in remaining:
        next_states = []
        for current, seen in states:
            for rel, neighbor in graph.neighbors(current, relation):
                if rel == relation and (not no_repeat or neighbor not in seen):
                    next_states.append((neighbor, seen | {neighbor}))
        states = next_states
        if not states:
            return 0
    return sum(1 for current, _ in states if target_type is None or graph.entity_types.get(current) == target_type)


def _has_legal_completion(graph: KnowledgeGraph, entity: str, remaining: tuple[str, ...], target_type: str | None,
                         visited: frozenset[str]) -> bool:
    states = [(entity, visited | {entity})]
    for index, relation in enumerate(remaining):
        next_states = []
        final = index == len(remaining) - 1
        for current, seen in states:
            for rel, neighbor in graph.neighbors(current, relation):
                if rel != relation or neighbor in seen:
                    continue
                if final:
                    if target_type is None or graph.entity_types.get(neighbor) == target_type:
                        return True
                else:
                    next_states.append((neighbor, seen | {neighbor}))
        states = next_states
        if not states:
            return False
    return not remaining and (target_type is None or graph.entity_types.get(entity) == target_type)


def exact_relation_heuristic(graph: KnowledgeGraph, relation_pattern: tuple[str, ...], target_type: str | None = None):
    def heuristic(state: State) -> float:
        remaining = relation_pattern[len(state.path):]
        if not remaining:
            return 0.0
        reachable = _has_legal_completion(
            graph, state.entity, remaining, target_type,
            visited=frozenset(edge[0] for edge in state.path) | {state.entity},
        )
        return float(len(remaining)) if reachable else float("inf")
    return heuristic


def pattern_potential(graph: KnowledgeGraph, relation_pattern: tuple[str, ...], target_type: str | None = None):
    def score(state: State) -> float:
        remaining = relation_pattern[len(state.path):]
        if not remaining:
            return 1.0
        visited = frozenset(edge[0] for edge in state.path) | {state.entity}
        relation = remaining[0]
        candidates = [(neighbor, visited | {neighbor}) for rel, neighbor in graph.neighbors(state.entity, relation)
                      if rel == relation and neighbor not in visited]
        if not candidates:
            return 0.0
        if len(remaining) == 1:
            return min(1.0, sum(target_type is None or graph.entity_types.get(neighbor) == target_type
                                for neighbor, _ in candidates) / 8.0)
        viable = sum(_has_legal_completion(graph, neighbor, remaining[1:], target_type, next_visited)
                     for neighbor, next_visited in candidates[:16])
        return min(1.0, viable / 8.0)
    return score
