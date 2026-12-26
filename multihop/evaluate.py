from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

from .expert_rules import make_candidate_checker
from .ga_optimize import optimize_ga
from .hybrid import hybrid_search
from .llm_guidance import LLMGuidance
from .path_value_model import PathValueModel, build_samples
from .search import State, astar, bfs, exact_relation_heuristic, pattern_potential, zero_heuristic

METHODS = ("bfs", "astar_zero", "astar", "ga_astar", "mcts", "classifier", "expert", "expert_hard", "hybrid", "llm_hybrid")


def _goal(graph, question):
    target_type = question.get("target_type")
    return lambda entity, path: (target_type is None or graph.entity_types.get(entity) == target_type) and len(path) == question["expected_hops"]


def run_question(graph, question: dict, method: str, budget: int = 100_000,
                 classifier: PathValueModel | None = None, weights=None, seed: int = 17,
                 llm: LLMGuidance | None = None, time_budget_ms: float | None = None,
                 mcts_iterations: int | None = None):
    if method in {"bfs", "astar_zero", "astar"}:
        goal = _goal(graph, question)
        pattern = tuple(question["relation_pattern"])
        if method == "bfs":
            return bfs(graph, question["start"], goal, question["max_hops"], budget, pattern,
                       time_budget_ms=time_budget_ms)
        if method == "astar_zero":
            return astar(graph, question["start"], goal, zero_heuristic, question["max_hops"], budget,
                         pattern, time_budget_ms=time_budget_ms)
        h = exact_relation_heuristic(graph, pattern, question.get("target_type"))
        tie_break = pattern_potential(graph, pattern, question.get("target_type"))
        return astar(graph, question["start"], goal, h, question["max_hops"], budget, pattern,
                     tie_break=tie_break, time_budget_ms=time_budget_ms)
    if method in {"ga_astar", "classifier", "expert", "expert_hard", "hybrid", "llm_hybrid", "mcts"}:
        return hybrid_search(graph, question, method, budget, classifier, weights,
                             expert_mode="hard" if method == "expert_hard" else "soft",
                             llm=llm if method == "llm_hybrid" else None, seed=seed,
                             time_budget_ms=time_budget_ms, mcts_iterations=mcts_iterations)
    raise ValueError(f"unknown method: {method}")


def validate_path(graph, question: dict, result) -> bool:
    payload = result.as_dict() if hasattr(result, "as_dict") else result
    if payload["status"] != "found" or len(payload["path"]) != question["expected_hops"]:
        return False
    if not question.get("answers"):
        return False
    current = question["start"]
    for index, edge in enumerate(payload["path"]):
        head, relation, tail = edge
        if head != current or relation != question["relation_pattern"][index]:
            return False
        if (relation, tail) not in graph.neighbors(head):
            return False
        current = tail
    return current in question["answers"]


def _classification_metrics(model, samples):
    tp = tn = fp = fn = 0
    for features, label in samples:
        predicted = model.predict(features) >= 0.5
        if predicted and label:
            tp += 1
        elif predicted and not label:
            fp += 1
        elif not predicted and label:
            fn += 1
        else:
            tn += 1
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "samples": total,
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "threshold": 0.5,
    }


def fit_models(graph, train_questions: list[dict], valid_questions: list[dict], test_questions: list[dict], seed: int = 23,
               ga_seeds: tuple[int, ...] = (23, 124, 225)):
    train_samples = build_samples(graph, train_questions, seed)
    valid_samples = build_samples(graph, valid_questions, seed + 1)
    test_samples = build_samples(graph, test_questions, seed + 2)
    ga_samples = [([features[0], features[3], features[4]], label) for features, label in train_samples]
    ga_runs = []
    for ga_seed in ga_seeds:
        candidate = optimize_ga(ga_samples, seed=ga_seed)
        candidate["validation_accuracy"] = _ga_accuracy(graph, candidate["weights"], valid_questions, valid_samples)
        candidate["test_accuracy"] = _ga_accuracy(graph, candidate["weights"], test_questions, test_samples)
        ga_runs.append(candidate)
    selected = max(ga_runs, key=lambda item: (item["validation_accuracy"], item["history"][-1]["fitness"]))
    ga = dict(selected)
    ga["runs"] = ga_runs
    ga["selected_seed"] = selected["seed"]
    model = PathValueModel()
    model.fit(train_samples)
    model_metrics = {
        "train": _classification_metrics(model, train_samples),
        "valid": _classification_metrics(model, valid_samples),
        "test": _classification_metrics(model, test_samples),
        "ga_runs": [{"seed": run["seed"], "train_fitness": run["history"][-1]["fitness"],
                     "valid_accuracy": run["validation_accuracy"], "test_accuracy": run["test_accuracy"]}
                    for run in ga_runs],
        "selected_ga_seed": selected["seed"],
        "leakage_policy": "models fitted on train samples only; valid selects GA seed; test is report-only",
    }
    return model, ga, {"train_samples": len(train_samples), "validation_samples": len(valid_samples),
                       "test_samples": len(test_samples), "classifier": model_metrics,
                       "ga_validation_accuracy": selected["validation_accuracy"],
                       "ga_test_accuracy": selected["test_accuracy"]}


def _model_accuracy(graph, model, questions, samples):
    correct = 0
    for features, label in samples:
        correct += (model.predict(features) >= 0.5) == bool(label)
    return correct / len(samples) if samples else 0.0


def _ga_accuracy(graph, weights, questions, samples):
    from .ga_optimize import fitness
    ga_samples = [([features[0], features[3], features[4]], label) for features, label in samples]
    return fitness(weights, ga_samples)


def evaluate_full(graph, splits: dict[str, list[dict]], output_dir: str | Path,
                  budget: int = 20_000, repeats: int = 5, seed: int = 17,
                  use_llm: bool = False, max_questions: int | None = None,
                  time_budget_ms: float | None = 2_000, mcts_iterations: int = 1_500,
                  llm_call_budget: int = 32, shard_index: int | None = None,
                  shard_count: int = 1, prepared_models: tuple | None = None,
                  resume: bool = False) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train, valid, test = splits["train"], splits["valid"], splits["test"]
    if prepared_models is None:
        model, ga, model_stats = fit_models(graph, train, valid, test, seed + 6)
        (output_dir / "ga_history.json").write_text(json.dumps(ga, ensure_ascii=False, indent=2), encoding="utf-8")
        model.save(output_dir / "path_value_model.json")
        (output_dir / "model_validation.json").write_text(json.dumps(model_stats, indent=2), encoding="utf-8")
    else:
        model, ga, model_stats = prepared_models
    test_questions = test[:max_questions] if max_questions is not None else test
    if shard_index is not None:
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise ValueError("invalid evaluation shard")
        test_questions = [question for index, question in enumerate(test_questions)
                          if index % shard_count == shard_index]
    checkpoint = output_dir / "records.jsonl"
    rows = []
    if resume and checkpoint.exists():
        raw_lines = checkpoint.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(raw_lines):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if index != len(raw_lines) - 1:
                    raise ValueError(f"corrupt checkpoint: {checkpoint}")
        checkpoint.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    elif not resume:
        checkpoint.write_text("", encoding="utf-8")
    expected_keys = {(q["id"], method, repeat, seed + repeat)
                     for q in test_questions for method in METHODS for repeat in range(repeats)}
    completed_keys = {(row["question_id"], row["method"], row["repeat"], row["seed"]) for row in rows}
    if len(completed_keys) != len(rows) or not completed_keys <= expected_keys:
        raise ValueError("checkpoint has duplicate or incompatible run identities")
    for question in test_questions:
        for method in METHODS:
            for repeat in range(repeats):
                run_seed = seed + repeat
                identity = (question["id"], method, repeat, run_seed)
                if identity in completed_keys:
                    continue
                run_llm = LLMGuidance(max_calls=llm_call_budget) if use_llm and method == "llm_hybrid" else None
                started = time.perf_counter()
                result = run_question(graph, question, method, budget, model, ga["weights"], run_seed, run_llm,
                                      time_budget_ms=time_budget_ms, mcts_iterations=mcts_iterations)
                elapsed_outer = (time.perf_counter() - started) * 1000
                payload = result.as_dict() if hasattr(result, "as_dict") else result
                path_valid = validate_path(graph, question, payload)
                answer = payload.get("answer")
                rows.append({
                    "question_id": question["id"], "category": question.get("category", "positive"),
                    "hops": question["expected_hops"], "method": method, "repeat": repeat, "seed": run_seed,
                    "status": payload["status"], "prediction": answer,
                    "answer_hit": bool(answer and answer in question.get("answers", [])),
                    "error_answer": bool(answer and answer not in question.get("answers", [])),
                    "negative_correct": (not bool(question.get("answers")) and payload["status"] == "no_solution"),
                    "path_valid": path_valid, "path": json.dumps(payload.get("path", []), ensure_ascii=False),
                    "expansions": payload.get("expansions", 0), "steps": payload.get("steps", 0),
                    "mcts_iterations": payload.get("iterations", payload.get("steps", 0)) if method == "mcts" else 0,
                    "mcts_configured_iterations": mcts_iterations if method == "mcts" else None,
                    "mcts_seed": run_seed if method == "mcts" else None,
                    "generated": payload.get("generated", 0), "rejected": payload.get("rejected", 0),
                    "redundant_ratio": payload.get("rejected", 0) / max(1, payload.get("generated", 0)),
                    "elapsed_ms": payload.get("elapsed_ms", elapsed_outer),
                    "budget_exhausted": payload["status"] in {"expansion_budget_exhausted", "iteration_budget_exhausted", "time_budget_exhausted"},
                    "expansion_budget_exhausted": payload["status"] == "expansion_budget_exhausted",
                    "iteration_budget_exhausted": payload["status"] == "iteration_budget_exhausted",
                    "time_budget_exhausted": payload["status"] == "time_budget_exhausted",
                    "real_no_solution": payload["status"] == "no_solution",
                    "classifier_score": None, "llm_score": None,
                    "score_sources": json.dumps(payload.get("score_sources", []), ensure_ascii=False),
                    "rule_rejection_rate": payload.get("rejected", 0) / max(1, payload.get("generated", 0)),
                    "rule_reasons": json.dumps([event for event in payload.get("trace", []) if event.get("event") == "rejected"], ensure_ascii=False),
                    "llm_enabled": method == "llm_hybrid" and run_llm is not None and run_llm.available,
                    "llm_calls": run_llm.stats.calls if run_llm is not None else 0,
                    "llm_failures": run_llm.stats.failures if run_llm is not None else 0,
                    "llm_input_tokens": run_llm.stats.input_tokens if run_llm is not None else 0,
                    "llm_output_tokens": run_llm.stats.output_tokens if run_llm is not None else 0,
                    "llm_latency_ms": run_llm.stats.latency_ms if run_llm is not None else 0.0,
                    "llm_cost_status": "not_priced" if run_llm is not None and run_llm.available else "not_called",
                    "llm_stats": json.dumps(payload.get("llm_stats"), ensure_ascii=False) if payload.get("llm_stats") else "",
                    "llm_error": run_llm.last_error if run_llm is not None else "",
                })
                with checkpoint.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
                    stream.flush()
                completed_keys.add(identity)
                if len(rows) % 100 == 0:
                    print(f"shard={shard_index} records={len(rows)}/{len(expected_keys)}", flush=True)
    if completed_keys != expected_keys:
        raise ValueError("incomplete shard run coverage")
    fields = list(rows[0]) if rows else ["question_id", "method", "status"]
    with (output_dir / "per_question.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows) if rows else []
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _ablations(rows, output_dir / "ablations.csv")
    _plot_full(rows, output_dir / "figures")
    return {"rows": len(rows), "summary": summary, "ga": ga, "model": model_stats}


def summarize(rows: list[dict]) -> list[dict]:
    groups = {}
    for row in rows:
        groups.setdefault((row["method"], row["hops"], row["category"]), []).append(row)
        groups.setdefault((row["method"], "all", row["category"]), []).append(row)
    summary = []
    for (method, hops, category), values in sorted(groups.items(), key=str):
        times = [r["elapsed_ms"] for r in values]
        summary.append({"method": method, "hops": hops, "category": category, "samples": len(values),
                        "answer_hit_rate": sum(r["answer_hit"] for r in values) / len(values),
                        "negative_correct_rate": (sum(r["negative_correct"] for r in values) /
                                                  sum(r["category"] != "positive" for r in values)
                                                  if any(r["category"] != "positive" for r in values) else None),
                        "path_valid_rate": sum(r["path_valid"] for r in values) / len(values),
                        "avg_expansions": statistics.mean(r["expansions"] for r in values),
                        "avg_mcts_iterations": statistics.mean(r["mcts_iterations"] for r in values),
                        "avg_steps": statistics.mean(r["steps"] for r in values),
                        "avg_path_length": statistics.mean(len(json.loads(r["path"])) for r in values),
                        "avg_redundant_ratio": statistics.mean(r["redundant_ratio"] for r in values),
                        "median_elapsed_ms": statistics.median(times),
                        "time_mad_ms": statistics.median(abs(t - statistics.median(times)) for t in times),
                        "error_answer_rate": sum(r["error_answer"] for r in values) / len(values),
                        "real_no_solution_rate": sum(r["real_no_solution"] for r in values) / len(values),
                        "expansion_budget_rate": sum(r["expansion_budget_exhausted"] for r in values) / len(values),
                        "iteration_budget_rate": sum(r["iteration_budget_exhausted"] for r in values) / len(values),
                        "time_budget_rate": sum(r["time_budget_exhausted"] for r in values) / len(values),
                        "budget_exhausted_rate": sum(r["budget_exhausted"] for r in values) / len(values),
                       })
    return summary


def _ablations(rows: list[dict], path: Path) -> None:
    chosen = [r for r in rows if r["repeat"] == 0 and r["category"] == "positive"]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        fields = ["question_id", "method", "answer_hit", "path_valid", "expansions", "rejected", "elapsed_ms"]
        writer = csv.DictWriter(fh, fieldnames=fields); writer.writeheader()
        for row in chosen:
            writer.writerow({key: row[key] for key in fields})


def _plot_full(rows: list[dict], directory: Path) -> None:
    if not rows:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    directory.mkdir(parents=True, exist_ok=True)
    methods = list(dict.fromkeys(row["method"] for row in rows))
    for filename, field, title in (("accuracy.png", "answer_hit", "Answer hit rate"),
                                   ("expansions.png", "expansions", "Average expansions")):
        values = [sum(bool(r[field]) if field == "answer_hit" else r[field] for r in rows if r["method"] == method) /
                  max(1, sum(r["method"] == method for r in rows)) for method in methods]
        fig, ax = plt.subplots(figsize=(10, 4)); ax.bar(methods, values); ax.set_title(title); ax.tick_params(axis="x", rotation=35); fig.tight_layout(); fig.savefig(directory / filename, dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    for method in methods:
        points = [r for r in rows if r["method"] == method and isinstance(r["hops"], int)]
        depths = sorted({r["hops"] for r in points})
        ax.plot(depths, [statistics.median(r["elapsed_ms"] for r in points if r["hops"] == depth) for depth in depths], marker="o", label=method)
    ax.set_xlabel("Hops"); ax.set_ylabel("Median milliseconds"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(directory / "time_by_hops.png", dpi=160); plt.close(fig)
