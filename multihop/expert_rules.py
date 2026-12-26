from __future__ import annotations

from dataclasses import dataclass

from .graph import KnowledgeGraph
from .search import State, _reachable_completions


RULE_IDS = ("relation_pattern_mismatch", "repeated_entity_cycle", "no_legal_completion_to_target")


@dataclass(frozen=True)
class RuleDecision:
    allowed: bool
    penalty: float
    reasons: tuple[str, ...]

    @property
    def rule_ids(self) -> tuple[str, ...]:
        return self.reasons


def check_candidate(graph: KnowledgeGraph, state: State, relation: str, neighbor: str,
                    relation_pattern: tuple[str, ...], target_type: str | None,
                    mode: str = "soft", cycle_penalty: float = 0.8) -> RuleDecision:
    reasons = []
    depth = len(state.path)
    if depth >= len(relation_pattern) or relation != relation_pattern[depth]:
        reasons.append("relation_pattern_mismatch")
    visited = {edge[0] for edge in state.path} | {state.entity}
    if neighbor in visited:
        reasons.append("repeated_entity_cycle")
    remaining = relation_pattern[depth + 1:]
    if remaining and _reachable_completions(graph, neighbor, remaining, target_type,
                                            visited=frozenset(visited | {neighbor})) == 0:
        reasons.append("no_legal_completion_to_target")
    hard_reasons = {"relation_pattern_mismatch"}
    if mode == "hard" and any(reason in hard_reasons for reason in reasons):
        return RuleDecision(False, 0.0, tuple(reasons))
    penalty = sum(cycle_penalty if reason == "repeated_entity_cycle" else 0.5 for reason in reasons)
    return RuleDecision(True, penalty, tuple(reasons))


def make_candidate_checker(graph: KnowledgeGraph, question: dict, mode: str = "soft"):
    pattern = tuple(question["relation_pattern"])
    target_type = question.get("target_type")
    def checker(state: State, relation: str, neighbor: str):
        decision = check_candidate(graph, state, relation, neighbor, pattern, target_type, mode)
        return decision.allowed, -decision.penalty, ",".join(decision.reasons) if decision.reasons else "expert_rules"
    return checker
