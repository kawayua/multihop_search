from __future__ import annotations

import json
import math
import random
from pathlib import Path

from .graph import KnowledgeGraph
from .search import State, _has_legal_completion


class PathValueModel:
    def __init__(self):
        self.weights: list[float] = []
        self.bias = 0.0

    @staticmethod
    def features(graph: KnowledgeGraph, question: dict, path: list[tuple[str, str, str]] | tuple,
                 historical_success: float = 0.0) -> list[float]:
        pattern = tuple(question["relation_pattern"])
        path = tuple(tuple(edge) for edge in path)
        prefix = [edge[1] for edge in path] == list(pattern[:len(path)])
        edge_exists = all((head, relation, tail) in graph.triple_set for head, relation, tail in path)
        entity_ok = not path or graph.entity_types.get(path[-1][2]) in {"Movie", "Genre", "Year", "User"}
        prefix = prefix and edge_exists
        repeated = len({edge[0] for edge in path} | ({path[-1][2]} if path else set())) < len(path) + 1
        remaining = pattern[len(path):]
        reachable = _has_legal_completion(
            graph, path[-1][2] if path else question["start"], remaining, question.get("target_type"),
            frozenset(edge[0] for edge in path) | ({path[-1][2]} if path else {question["start"]}),
        ) if remaining else (not question.get("target_type") or graph.entity_types.get(path[-1][2]) == question["target_type"])
        target_match = bool(path and question.get("target_type") and graph.entity_types.get(path[-1][2]) == question["target_type"])
        return [float(prefix), float(entity_ok), float(not repeated), float(reachable), float(target_match),
                len(path) / max(1, question["max_hops"]), float(historical_success)]

    def fit(self, samples: list[tuple[list[float], int]], epochs: int = 400, lr: float = 0.8, l2: float = 0.01) -> None:
        if not samples:
            raise ValueError("training samples are required")
        self.weights = [0.0] * len(samples[0][0])
        self.bias = 0.0
        count = len(samples)
        for _ in range(epochs):
            gradients = [0.0] * len(self.weights)
            bias_gradient = 0.0
            for features, label in samples:
                error = self.predict(features) - label
                bias_gradient += error
                for index, value in enumerate(features):
                    gradients[index] += error * value
            self.bias -= lr * bias_gradient / count
            self.weights = [weight - lr * (gradient / count + l2 * weight)
                            for weight, gradient in zip(self.weights, gradients)]

    def predict(self, features: list[float]) -> float:
        if not self.weights:
            return 0.5
        z = self.bias + sum(weight * value for weight, value in zip(self.weights, features))
        return 1 / (1 + math.exp(-max(-30, min(30, z))))

    def as_dict(self) -> dict:
        return {"weights": self.weights, "bias": self.bias, "features": ["prefix_valid", "entity_type_valid", "no_repeat", "completion_reachable", "target_match", "normalized_depth", "historical_success"]}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> PathValueModel:
        model = cls()
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        model.weights, model.bias = payload["weights"], payload["bias"]
        return model


def build_samples(graph: KnowledgeGraph, questions: list[dict], seed: int = 31,
                  max_per_depth: int = 8) -> list[tuple[list[float], int]]:
    rng = random.Random(seed)
    samples = []
    for question in questions:
        pattern = tuple(question["relation_pattern"])
        states = [(question["start"], ())]
        for depth, expected_relation in enumerate(pattern):
            candidates = []
            for entity, path in states:
                edges = graph.neighbors(entity, expected_relation)
                if not edges:
                    continue
                chosen = rng.sample(edges, min(max_per_depth, len(edges)))
                for relation, neighbor in chosen:
                    if relation != expected_relation:
                        continue
                    candidate = path + ((entity, relation, neighbor),)
                    visited = frozenset(edge[0] for edge in candidate) | {neighbor}
                    remaining = pattern[depth + 1:]
                    success = _has_legal_completion(graph, neighbor, remaining, question.get("target_type"), visited)
                    candidates.append((neighbor, candidate, PathValueModel.features(graph, question, candidate), int(success)))
            if len(candidates) > max_per_depth:
                candidates = rng.sample(candidates, max_per_depth)
            samples.extend((features, label) for _, _, features, label in candidates)
            states = [(entity, path) for entity, path, _, _ in candidates]
    rng.shuffle(samples)
    return samples
