from __future__ import annotations

from dataclasses import dataclass

from .expert_rules import make_candidate_checker
from .ga_optimize import normalize
from .mcts import mcts
from .path_value_model import PathValueModel
from .search import State, _reachable_completions, astar, exact_relation_heuristic, pattern_potential


@dataclass(frozen=True)
class HybridConfig:
    use_ga_weights: bool = True
    use_classifier: bool = True
    use_expert_rules: bool = True
    expert_mode: str = "soft"
    use_reachability_heuristic: bool = True
    use_llm: bool = False


def hybrid_search(graph, question: dict, method: str, budget: int = 100_000,
                  classifier: PathValueModel | None = None, weights: tuple[float, float, float] | None = None,
                  expert_mode: str = "soft", llm=None, seed: int = 17,
                  time_budget_ms: float | None = None, mcts_iterations: int | None = None,
                  config: HybridConfig | None = None) -> dict:
    config = config or HybridConfig(
        use_ga_weights=method == "ga_astar",
        use_classifier=method in {"classifier", "hybrid", "llm_hybrid"},
        use_expert_rules=method in {"expert", "expert_hard", "hybrid", "llm_hybrid"},
        expert_mode=expert_mode,
        use_reachability_heuristic=method in {"ga_astar", "classifier", "expert", "expert_hard", "hybrid", "llm_hybrid"},
        use_llm=llm is not None,
    )
    target_type = question.get("target_type")
    pattern = tuple(question["relation_pattern"])
    goal = lambda entity, path: (target_type is None or graph.entity_types.get(entity) == target_type) and len(path) == question["expected_hops"]
    if method == "mcts":
        return mcts(graph, question["start"], goal, pattern, question["max_hops"],
                    iterations=mcts_iterations or budget, seed=seed, target_type=target_type,
                    timeout_seconds=(time_budget_ms / 1000 if time_budget_ms is not None else None))

    base_h = exact_relation_heuristic(graph, pattern, question.get("target_type"))
    potential = pattern_potential(graph, pattern, question.get("target_type"))
    params = normalize(weights if config.use_ga_weights and weights else (0.65, 0.20, 0.15))
    checker = make_candidate_checker(graph, question, config.expert_mode) if config.use_expert_rules else None
    llm_sources = []

    def combined_h(state: State) -> float:
        remaining = max(0, len(pattern) - len(state.path))
        if remaining == 0:
            return 0.0
        completion_count = _reachable_completions(
            graph, state.entity, pattern[len(state.path):], question.get("target_type"),
            visited=frozenset(edge[0] for edge in state.path) | {state.entity})
        if completion_count == 0:
            return float("inf")
        return float(remaining)

    def tie_break(state: State) -> float:
        score = 0.0
        if config.use_ga_weights:
            features = [potential(state),
                        float(bool(state.path) and graph.entity_types.get(state.entity) == target_type),
                        1.0 / (1.0 + len(graph.neighbors(state.entity)))]
            score += sum(weight * value for weight, value in zip(params.as_tuple(), features))
        if config.use_classifier and classifier:
            features = classifier.features(graph, question, state.path)
            score += params.target_type * classifier.predict(features)
        if config.use_llm and llm is not None:
            llm_score, llm_source = llm.score(graph, question, state)
            llm_sources.append(llm_source)
            score += params.branching * llm_score
        return score

    candidate_score = checker if config.use_expert_rules else None
    heuristic = combined_h if config.use_reachability_heuristic else base_h
    result = astar(graph, question["start"], goal, heuristic,
                   question["max_hops"], budget, pattern,
                   tie_break=tie_break if config.use_ga_weights or config.use_classifier or config.use_llm else None,
                   candidate_score=candidate_score, time_budget_ms=time_budget_ms)
    payload = result.as_dict()
    payload["method"] = method
    payload["rule_rejections"] = result.rejected
    payload["candidate_trace_count"] = len(result.trace or [])
    payload["score_sources"] = sorted(set({event.get("source", "search") for event in (result.trace or [])} | set(llm_sources)))
    payload["llm_stats"] = llm.stats_dict() if llm is not None else None
    if payload["status"] == "found" and llm is not None:
        payload["explanation"] = llm.explain_verified_path(graph, result.path)
    return payload
