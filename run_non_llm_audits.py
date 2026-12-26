from __future__ import annotations

import csv
import hashlib
import json
import platform
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from multihop.dataset import make_full_splits
from multihop.evaluate import METHODS, run_question, validate_path, _classification_metrics
from multihop.expert_rules import RULE_IDS, check_candidate
from multihop.ga_optimize import fitness, optimize_ga
from multihop.graph import build_graph
from multihop.hybrid import HybridConfig, hybrid_search
from multihop.mcts import mcts
from multihop.path_value_model import PathValueModel, build_samples
from multihop.search import State

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent.parent / "ml-latest-small"
FORMAL = ROOT / "results" / "formal_10shards_20261222"
OUT = ROOT / "results" / "specialized" / "non_llm_audits_v1"


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def result_summary(rows: list[dict]) -> dict:
    if not rows:
        return {}
    return {
        "samples": len(rows),
        "answer_hit_rate": sum(row["answer_hit"] for row in rows) / len(rows),
        "path_valid_rate": sum(row["path_valid"] for row in rows) / len(rows),
        "budget_exhausted_rate": sum(row["budget_exhausted"] for row in rows) / len(rows),
        "median_elapsed_ms": statistics.median(row["elapsed_ms"] for row in rows),
        "median_expansions": statistics.median(row["expansions"] for row in rows),
    }


def mcts_scan(graph, questions: list[dict]) -> None:
    configs = [(100, 1, 50), (300, 2, 200), (1000, 4, 1000), (1500, 8, 2000)]
    rows = []
    traces = OUT / "mcts_traces"
    for config_index, (iterations, rollout_depth, timeout_ms) in enumerate(configs):
        for question in questions:
            for seed in (17, 41, 73):
                goal = lambda entity, path, q=question: (
                    graph.entity_types.get(entity) == q.get("target_type") and len(path) == q["expected_hops"])
                result = mcts(graph, question["start"], goal, tuple(question["relation_pattern"]),
                              question["max_hops"], iterations=iterations, seed=seed,
                              rollout_depth=rollout_depth, timeout_seconds=timeout_ms / 1000,
                              target_type=question.get("target_type"))
                valid = validate_path(graph, question, result)
                row = {"config": config_index, "question_id": question["id"], "category": question.get("category"),
                       "hops": question["expected_hops"], "seed": seed, "iterations_configured": iterations,
                       "rollout_depth": rollout_depth, "timeout_ms": timeout_ms,
                       "status": result["status"], "answer_hit": bool(result.get("answer") in question.get("answers", [])),
                       "path_valid": valid, "expansions": result.get("expansions", 0),
                       "iterations": result.get("iterations", result.get("steps", 0)),
                       "elapsed_ms": result.get("elapsed_ms", 0.0),
                       "budget_exhausted": result["status"] in {"iteration_budget_exhausted", "time_budget_exhausted"}}
                rows.append(row)
                if config_index == 0 and seed == 17 and question is questions[0]:
                    write_json(traces / f"{question['id']}_seed17.json", result)
    write_csv(OUT / "mcts_per_run.csv", rows)
    grouped = []
    for config in sorted({row["config"] for row in rows}):
        values = [row for row in rows if row["config"] == config]
        grouped.append({"config": config, "iterations_configured": values[0]["iterations_configured"],
                        "rollout_depth": values[0]["rollout_depth"], "timeout_ms": values[0]["timeout_ms"],
                        **result_summary(values), "avg_iterations": statistics.mean(row["iterations"] for row in values)})
    write_csv(OUT / "mcts_summary.csv", grouped)


def classifier_and_ga(graph, splits: dict[str, list[dict]]) -> None:
    samples = {name: build_samples(graph, rows, 23) for name, rows in splits.items()}
    feature_names = ["prefix_valid", "entity_type_valid", "no_repeat", "completion_reachable",
                     "target_match", "normalized_depth", "historical_success"]
    write_json(OUT / "classifier_feature_schema.json", {"features": feature_names,
                                                         "completion_reachable_index": 3,
                                                         "label_policy": "legal completion to target"})
    model = PathValueModel()
    model.fit(samples["train"])
    metrics = {name: _classification_metrics(model, values) for name, values in samples.items()}
    for value in metrics.values():
        value["feature_names"] = feature_names
    write_json(OUT / "classifier_metrics.json", metrics)
    fingerprints = {}
    for name, questions in splits.items():
        fingerprints[name] = {
            "path": set(), "entity_path": set(), "prefix": set(), "start": {q["start"] for q in questions},
            "relation_template": {tuple(q["relation_pattern"]) for q in questions}}
        for q in questions:
            gold_path = tuple(tuple(edge) for edge in q.get("gold_path", []))
            fingerprints[name]["path"].add((q["start"], tuple(q["relation_pattern"]), gold_path))
            fingerprints[name]["entity_path"].add(tuple(edge[0] for edge in gold_path) +
                                                   ((gold_path[-1][2],) if gold_path else (None,)))
            fingerprints[name]["prefix"].add((q["start"], tuple(q["relation_pattern"][:2])))
    leakage = {}
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        leakage[f"{left}_{right}"] = {key: len(fingerprints[left][key] & fingerprints[right][key])
                                       for key in ("path", "entity_path", "prefix", "start", "relation_template")}
    write_json(OUT / "leakage_audit.json", leakage)
    ga_rows = []
    ga_full = [({"features": [x[0][0], x[0][3], x[0][4]], "label": x[1]}) for x in samples["train"]]
    ga_no_completion = [({"features": [x[0][0], x[0][4]], "label": x[1]}) for x in samples["train"]]
    for name, values in (("full", ga_full), ("without_completion_reachable", ga_no_completion)):
        for seed in (23, 124, 225, 326, 427):
            if name == "full":
                result = optimize_ga(values, seed=seed)
            else:
                result = optimize_ga(values, seed=seed)
            valid_values = [({"features": [x[0][0], x[0][3], x[0][4]], "label": x[1]} if name == "full"
                             else {"features": [x[0][0], x[0][4]], "label": x[1]}) for x in samples["valid"]]
            test_values = [({"features": [x[0][0], x[0][3], x[0][4]], "label": x[1]} if name == "full"
                            else {"features": [x[0][0], x[0][4]], "label": x[1]}) for x in samples["test"]]
            ga_rows.append({"feature_set": name, "seed": seed, "generations": result["generations"],
                            "weights": json.dumps(result["weights"]),
                            "train_fitness": fitness(result["weights"], values),
                            "valid_accuracy": fitness(result["weights"], valid_values),
                            "test_accuracy": fitness(result["weights"], test_values)})
    write_csv(OUT / "ga_feature_ablation.csv", ga_rows)

    cases = []
    for name, values in samples.items():
        for features, label in values:
            predicted = model.predict(features) >= 0.5
            if predicted != bool(label):
                cases.append({"split": name, "label": label, "predicted": int(predicted),
                              "score": model.predict(features), "features": features})
                if len(cases) >= 100:
                    break
        if len(cases) >= 100:
            break
    write_json(OUT / "classifier_misclassified_cases.json", cases)


def expert_audit(graph, questions: list[dict]) -> None:
    counts = Counter()
    events = []
    overpruned = []
    for question in questions:
        if not question.get("gold_path"):
            continue
        state = State(question["start"], ())
        for head, expected_relation, gold_neighbor in question["gold_path"]:
            candidates = graph.neighbors(state.entity)
            for relation, neighbor in candidates:
                for mode in ("soft", "hard"):
                    decision = check_candidate(graph, state, relation, neighbor,
                                               tuple(question["relation_pattern"]), question.get("target_type"), mode)
                    if not decision.rule_ids:
                        continue
                    is_gold = relation == expected_relation and neighbor == gold_neighbor
                    event = {"question_id": question["id"], "mode": mode, "state_depth": len(state.path),
                             "rule_ids": list(decision.rule_ids), "allowed": decision.allowed,
                             "penalty": decision.penalty, "candidate_edge": [state.entity, relation, neighbor],
                             "is_on_gold_path": is_gold}
                    events.append(event)
                    for rule in decision.rule_ids:
                        counts[(mode, rule)] += 1
                    if is_gold and mode == "hard" and not decision.allowed:
                        overpruned.append(event)
            state = State(gold_neighbor, state.path + ((head, expected_relation, gold_neighbor),))

    if questions:
        q = questions[0]
        state = State(q["start"], ())
        synthetic = [("wrong_relation", "Movie:missing"), ("LIKES", q["start"])]
        for relation, neighbor in synthetic:
            decision = check_candidate(graph, state, relation, neighbor,
                                       tuple(q["relation_pattern"]), q.get("target_type"), "hard")
            events.append({"question_id": q["id"], "mode": "hard", "state_depth": 0,
                           "rule_ids": list(decision.rule_ids), "allowed": decision.allowed,
                           "penalty": decision.penalty, "candidate_edge": [state.entity, relation, neighbor],
                           "is_on_gold_path": False, "synthetic": True})
            for rule in decision.rule_ids:
                counts[("hard", rule)] += 1
    write_json(OUT / "rule_inventory.json", {"rule_ids": list(RULE_IDS),
                                              "hard_rules": ["relation_pattern_mismatch"],
                                              "note": "A* reachability pruning is audited separately from expert rules"})
    write_csv(OUT / "rule_summary.csv", [{"mode": mode, "rule_id": rule, "trigger_count": count}
                                          for (mode, rule), count in sorted(counts.items())])
    write_json(OUT / "rule_events.json", events)
    write_json(OUT / "overprune_cases.json", overpruned)


def hybrid_ablation(graph, questions: list[dict], model: PathValueModel, weights: tuple[float, ...]) -> None:
    configs = {
        "no_modules": HybridConfig(False, False, False, "soft", False, False),
        "ga_only": HybridConfig(True, False, False, "soft", True, False),
        "classifier_only": HybridConfig(False, True, False, "soft", True, False),
        "expert_soft": HybridConfig(False, False, True, "soft", True, False),
        "expert_hard": HybridConfig(False, False, True, "hard", True, False),
        "ga_classifier": HybridConfig(True, True, False, "soft", True, False),
        "ga_expert": HybridConfig(True, False, True, "soft", True, False),
        "classifier_expert": HybridConfig(False, True, True, "soft", True, False),
        "all_non_llm": HybridConfig(True, True, True, "soft", True, False),
    }
    rows = []
    for name, config in configs.items():
        for question in questions:
            result = hybrid_search(graph, question, "hybrid", budget=20_000, classifier=model,
                                   weights=weights, seed=17, time_budget_ms=2_000, config=config)
            payload = result.as_dict() if hasattr(result, "as_dict") else result
            rows.append({"config": name, "question_id": question["id"], "category": question.get("category"),
                         "answer_hit": bool(payload.get("answer") in question.get("answers", [])),
                         "path_valid": validate_path(graph, question, payload),
                         "status": payload["status"], "expansions": payload.get("expansions", 0),
                         "elapsed_ms": payload.get("elapsed_ms", 0.0),
                         "budget_exhausted": payload["status"] in {"expansion_budget_exhausted", "time_budget_exhausted"},
                         "rule_rejections": payload.get("rule_rejections", 0)})
    write_csv(OUT / "hybrid_ablation_per_question.csv", rows)
    summary = []
    for name in configs:
        values = [row for row in rows if row["config"] == name]
        summary.append({"config": name, **result_summary(values),
                        "negative_correct_rate": sum((not row["answer_hit"]) and row["status"] == "no_solution"
                                                       for row in values if row["category"] != "multi_branch") /
                        max(1, sum(row["category"] != "multi_branch" for row in values))})
    write_csv(OUT / "hybrid_ablation_summary.csv", summary)


def hybrid_status() -> None:
    write_json(OUT / "hybrid_ablation_status.json", {
        "status": "measured_non_llm_module_switches",
        "available_baselines": ["no_modules", "ga_only", "classifier_only", "expert_soft", "expert_hard",
                                 "ga_classifier", "ga_expert", "classifier_expert", "all_non_llm"],
        "formal_baseline_source": str(FORMAL / "summary.json"),
        "llm": "excluded; no network calls made",
    })


def main() -> None:
    graph = build_graph(DATA)
    splits = make_full_splits(graph, None, ROOT / "data", seed=41)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "environment.json", {"python": sys.version, "platform": platform.platform(),
                                           "cwd": str(Path.cwd()), "temp": str(Path(__import__('tempfile').gettempdir())),
                                           "command": "python run_non_llm_audits.py", "llm_calls": 0})
    questions = [q for q in splits["test"] if q.get("category") in {"multi_branch", "unanswerable_type_constraint", "dead_end"}][:30]
    mcts_scan(graph, questions)
    classifier_and_ga(graph, splits)
    expert_audit(graph, splits["test"])
    model = PathValueModel.load(FORMAL / "path_value_model.json")
    ga = json.loads((FORMAL / "ga_history.json").read_text(encoding="utf-8"))
    hybrid_ablation(graph, splits["test"][:30], model, tuple(ga["weights"]))
    hybrid_status()
    write_json(OUT / "run_metadata.json", {"status": "non_llm_specialized_audits", "mcts_questions": len(questions),
                                           "dataset_seed": 41, "llm_enabled": False,
                                           "formal_baseline": str(FORMAL)})
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
