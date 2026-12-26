from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class HeuristicWeights:
    reachable: float = 0.65
    target_type: float = 0.20
    branching: float = 0.15

    def as_tuple(self) -> tuple[float, float, float]:
        return self.reachable, self.target_type, self.branching


def normalize(weights: tuple[float, float, float]) -> HeuristicWeights:
    clipped = [max(0.0, float(value)) for value in weights]
    total = sum(clipped)
    if total == 0:
        return HeuristicWeights(1 / 3, 1 / 3, 1 / 3)
    return HeuristicWeights(*(value / total for value in clipped))


def fitness(weights: tuple[float, ...], examples: list[dict], feature_indices: tuple[int, ...] | None = None) -> float:
    params = normalize(weights).as_tuple() if len(weights) == 3 else tuple(max(0.0, float(value)) for value in weights)
    if len(params) != len(weights):
        total = sum(params)
        params = tuple(value / total for value in params) if total else tuple(1 / len(params) for _ in params)
    if not examples:
        return 0.0
    indices = feature_indices or tuple(range(len(weights)))
    correct = 0
    for example in examples:
        if isinstance(example, dict):
            features, label = example["features"], example["label"]
        else:
            features, label = example
        score = sum(weight * features[index] for weight, index in zip(params, indices))
        correct += (score >= 0.5) == bool(label)
    return correct / len(examples)


def optimize_ga(examples: list[dict], seed: int = 23, population_size: int = 24,
                generations: int = 30, elite_count: int = 3, mutation_rate: float = 0.18,
                train_indices: list[int] | None = None, min_generations: int = 10) -> dict:
    rng = random.Random(seed)
    training = [examples[i] for i in (train_indices if train_indices is not None else range(len(examples)))]
    dimension = len(training[0]["features"] if isinstance(training[0], dict) else training[0][0]) if training else 3
    population = [tuple(rng.random() for _ in range(dimension)) for _ in range(population_size)]
    history = []
    best = None
    for generation in range(generations):
        ranked = sorted(population, key=lambda chromosome: fitness(chromosome, training), reverse=True)
        best = ranked[0]
        history.append({"generation": generation, "fitness": fitness(best, training),
                        "mean_fitness": sum(fitness(chromosome, training) for chromosome in population) / len(population),
                        "weights": normalize(best).as_tuple()})
        elites = ranked[:elite_count]
        next_population = list(elites)
        while len(next_population) < population_size:
            parent_a, parent_b = rng.sample(ranked[:max(elite_count + 2, population_size // 2)], 2)
            child = []
            for left, right in zip(parent_a, parent_b):
                value = (left + right) / 2
                if rng.random() < mutation_rate:
                    value = min(1.0, max(0.0, value + rng.gauss(0, 0.2)))
                child.append(value)
            next_population.append(tuple(child))
        population = next_population
        if history[-1]["fitness"] >= 1.0 and generation + 1 >= min_generations:
            break
    final_weights = normalize(best or (1, 1, 1)).as_tuple() if dimension == 3 else tuple(best or (1 / dimension,) * dimension)
    total = sum(final_weights)
    final_weights = tuple(value / total for value in final_weights) if total else tuple(1 / dimension for _ in final_weights)
    return {"weights": final_weights, "history": history,
            "seed": seed, "generations": len(history), "train_size": len(training)}
