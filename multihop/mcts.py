from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable

from .graph import KnowledgeGraph
from .search import Goal, _has_legal_completion


@dataclass
class Node:
    entity: str
    path: tuple[tuple[str, str, str], ...]
    parent: Node | None = None
    action: tuple[str, str] | None = None
    children: list[Node] = field(default_factory=list)
    visits: int = 0
    value: float = 0.0
    unexpanded: list[tuple[str, str]] = field(default_factory=list)


def mcts(graph: KnowledgeGraph, start: str, goal: Goal, relation_pattern: tuple[str, ...],
         max_hops: int = 4, iterations: int = 1000, seed: int = 17,
         rollout_depth: int | None = None, timeout_seconds: float | None = None,
         target_type: str | None = None) -> dict:
    rng = random.Random(seed)
    started = time.perf_counter()
    if not _has_legal_completion(graph, start, relation_pattern, target_type, frozenset({start})):
        return {"status": "no_solution", "answer": None, "path": [], "hops": 0,
                "expansions": 0, "generated": 0, "steps": 0, "iterations": 0,
                "elapsed_ms": (time.perf_counter() - started) * 1000, "seed": seed,
                "iterations_configured": iterations, "rollout_depth": rollout_depth or max_hops,
                "timeout_seconds": timeout_seconds,
                "stop_reason": "no_legal_completion", "trace": []}
    root = Node(start, ())
    root.unexpanded = _actions(graph, root, relation_pattern, max_hops)
    best_path: tuple[tuple[str, str, str], ...] = ()
    best_reward = 0.0
    expansions = generated = steps = 0
    trace: list[dict] = []
    rollout_depth = rollout_depth or max_hops
    stop_reason = "iteration_budget"
    for iteration in range(iterations):
        if timeout_seconds is not None and time.perf_counter() - started >= timeout_seconds:
            stop_reason = "time_budget"
            break
        node = root
        while node.visits and not goal(node.entity, node.path) and len(node.path) < max_hops:
            if node.unexpanded:
                break
            if not node.children:
                break
            node = max(node.children, key=lambda child: (
                float("inf") if child.visits == 0 else child.value / child.visits +
                math.sqrt(2.0) * math.sqrt(math.log(max(1, node.visits)) / child.visits),
                -len(child.path)))
        if not goal(node.entity, node.path) and len(node.path) < max_hops and node.unexpanded:
            relation, neighbor = node.unexpanded.pop(rng.randrange(len(node.unexpanded)))
            path = node.path + ((node.entity, relation, neighbor),)
            child = Node(neighbor, path, node, (relation, neighbor))
            child.unexpanded = _actions(graph, child, relation_pattern, max_hops)
            node.children.append(child)
            node = child
            expansions += 1
            generated += 1
        rollout = node
        while not goal(rollout.entity, rollout.path) and len(rollout.path) < min(max_hops, len(node.path) + rollout_depth):
            actions = _actions(graph, rollout, relation_pattern, max_hops)
            if not actions:
                break
            relation, neighbor = rng.choice(actions)
            path = rollout.path + ((rollout.entity, relation, neighbor),)
            rollout = Node(neighbor, path)
            generated += 1
        reward = 1.0 if goal(rollout.entity, rollout.path) else 0.0
        if reward > best_reward:
            best_reward, best_path = reward, rollout.path
        steps += 1
        cursor: Node | None = node
        while cursor is not None:
            cursor.visits += 1
            cursor.value += reward
            cursor = cursor.parent
        if len(trace) < 500:
            trace.append({"iteration": iteration + 1, "leaf": rollout.entity, "reward": reward,
                          "path": [list(edge) for edge in rollout.path]})
        if best_reward == 1.0 and iteration >= min(25, iterations // 5):
            stop_reason = "solution_found"
            break
    status = "found" if best_reward else (
        "time_budget_exhausted" if stop_reason == "time_budget" else
        "iteration_budget_exhausted" if stop_reason == "iteration_budget" else "no_solution"
    )
    path = list(best_path)
    return {"status": status, "answer": path[-1][2] if path else None, "path": [list(edge) for edge in path],
            "hops": len(path), "expansions": expansions, "generated": generated, "steps": steps,
            "iterations": steps, "iterations_configured": iterations, "rollout_depth": rollout_depth,
            "timeout_seconds": timeout_seconds,
            "elapsed_ms": (time.perf_counter() - started) * 1000, "seed": seed,
            "stop_reason": stop_reason, "trace": trace}


def _actions(graph: KnowledgeGraph, node: Node, relation_pattern: tuple[str, ...], max_hops: int) -> list[tuple[str, str]]:
    depth = len(node.path)
    if depth >= max_hops or depth >= len(relation_pattern):
        return []
    expected = relation_pattern[depth]
    visited = {edge[0] for edge in node.path} | {node.entity}
    return [(relation, neighbor) for relation, neighbor in graph.neighbors(node.entity, expected)
            if relation == expected and neighbor not in visited]
