from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from multihop.dataset import generate_questions, make_full_splits, validate_gold_paths
from multihop.evaluate import METHODS, evaluate_full, fit_models, run_question, summarize, _ablations, _plot_full
from multihop.graph import build_graph
from multihop.llm_guidance import LLMGuidance
from multihop.path_value_model import PathValueModel, build_samples

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent.parent / "ml-latest-small"


def load_base_questions(graph):
    path = ROOT / "data" / "questions.json"
    questions = json.loads(path.read_text(encoding="utf-8")) if path.exists() else generate_questions(graph, path)
    validate_gold_paths(graph, questions)
    return questions


def load_splits(graph):
    paths = {name: ROOT / "data" / f"questions_{name}.json" for name in ("train", "valid", "test")}
    if not all(path.exists() for path in paths.values()):
        return make_full_splits(graph, load_base_questions(graph), ROOT / "data", per_start=12)
    return {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}


def merge_shards(shard_dirs, questions, repeats, seed=17):
    rows = []
    for index, directory in enumerate(shard_dirs):
        shard_rows = [json.loads(line) for line in (directory / "records.jsonl").read_text(encoding="utf-8").splitlines()]
        expected = {(q["id"], method, repeat, seed + repeat)
                    for number, q in enumerate(questions) if number % len(shard_dirs) == index
                    for method in METHODS for repeat in range(repeats)}
        actual = {(row["question_id"], row["method"], row["repeat"], row["seed"]) for row in shard_rows}
        if len(actual) != len(shard_rows) or actual != expected:
            raise ValueError(f"incomplete or duplicate shard records: {directory}")
        rows.extend(shard_rows)
    if len(rows) != len(questions) * len(METHODS) * repeats:
        raise ValueError("incomplete merged run coverage")
    return rows


def main():
    parser = argparse.ArgumentParser(description="知识图谱多跳搜索完整版实验入口")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--method", choices=(*METHODS, "compare", "evaluate", "split"), default="compare")
    parser.add_argument("--question", default="q01")
    parser.add_argument("--split", choices=("train", "valid", "test"), default="test")
    parser.add_argument("--budget", type=int, default=20_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-questions", type=int, default=None, help="仅用于烟测；正式评测默认全量题集")
    parser.add_argument("--result-dir", type=Path, default=None, help="结果目录；正式评测默认创建版本化目录")
    parser.add_argument("--time-budget-ms", type=float, default=2000.0)
    parser.add_argument("--mcts-iterations", type=int, default=1500)
    parser.add_argument("--llm-call-budget", type=int, default=32)
    parser.add_argument("--shards", type=int, default=1, help="完整评测分片数；正式推荐 10")
    parser.add_argument("--resume", action="store_true", help="跳过已经完成的分片")
    parser.add_argument("--llm", action="store_true", help="启用可选 LLM 节点估值")
    parser.add_argument("--trace", action="store_true", help="保存当前题搜索轨迹")
    args = parser.parse_args()
    graph = build_graph(args.data)
    (ROOT / "data" / "graph_stats.json").write_text(json.dumps(graph.stats(), indent=2), encoding="utf-8")
    splits = load_splits(graph)
    if args.method == "split":
        print({key: len(rows) for key, rows in splits.items()})
        return
    if args.method == "evaluate":
        splits = make_full_splits(graph, None, ROOT / "data", seed=41)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_dir = args.result_dir or (ROOT / "results" / f"formal_{run_id}")
        output_dir.mkdir(parents=True, exist_ok=True)
        if args.shards < 1:
            raise SystemExit("--shards must be at least 1")
        config = {"dataset_seed": 41, "evaluation_seed": 17, "budget": args.budget,
                  "time_budget_ms": args.time_budget_ms, "mcts_iterations": args.mcts_iterations,
                  "llm_call_budget": args.llm_call_budget, "repeats": args.repeats,
                  "max_questions": args.max_questions, "shards": args.shards,
                  "llm_enabled": bool(args.llm), "methods": list(METHODS),
                  "questions_sha256": hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest(),
                  "graph_stats": graph.stats(),
                  "data_sha256": {name: hashlib.sha256((args.data / name).read_bytes()).hexdigest()
                                  for name in ("movies.csv", "ratings.csv")},
                  "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in [Path(__file__), *sorted((ROOT / "multihop").glob("*.py"))]}}
        config_path = output_dir / "run_config.json"
        if config_path.exists():
            if not args.resume or json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise SystemExit("评测配置与现有输出不一致；请使用新的 --result-dir")
        else:
            if args.resume and any((output_dir / "shards" / f"shard_{i:02d}" / "records.jsonl").exists()
                                   for i in range(args.shards)):
                raise SystemExit("检查点缺少配置指纹，不能安全续跑；请使用新的 --result-dir")
            config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        shared_model_path = output_dir / "path_value_model.json"
        shared_ga_path = output_dir / "ga_history.json"
        shared_stats_path = output_dir / "model_validation.json"
        shard_dirs = [output_dir / "shards" / f"shard_{index:02d}" for index in range(args.shards)]
        shard_dirs[0].parent.mkdir(parents=True, exist_ok=True)
        if args.resume and all(path.exists() for path in
                               (shared_model_path, shared_ga_path, shared_stats_path)):
            model = PathValueModel.load(shared_model_path)
            ga = json.loads(shared_ga_path.read_text(encoding="utf-8"))
            model_stats = json.loads(shared_stats_path.read_text(encoding="utf-8"))
        else:
            model, ga, model_stats = fit_models(graph, splits["train"], splits["valid"], splits["test"], 23)
            model.save(shared_model_path)
            shared_ga_path.write_text(json.dumps(ga, ensure_ascii=False, indent=2), encoding="utf-8")
            shared_stats_path.write_text(json.dumps(model_stats, ensure_ascii=False, indent=2), encoding="utf-8")
        model_paths = (shared_model_path, shared_ga_path, shared_stats_path)
        model_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in model_paths}
        manifest_path = output_dir / "model_manifest.json"
        if args.resume and manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != model_hashes:
                raise SystemExit("共享模型指纹不一致，拒绝混用检查点")
        else:
            manifest_path.write_text(json.dumps(model_hashes, indent=2), encoding="utf-8")
        metadata_path = output_dir / "run_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if args.resume and metadata_path.exists() else {
            "run_id": run_id, "config": config, "mode": "formal" if args.max_questions is None else "smoke_test"}
        metadata.update(status="running", expected_records=len(splits["test"][:args.max_questions]) * len(METHODS) * args.repeats)
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        shards_dir = output_dir / "shards"
        shards_dir.mkdir(exist_ok=True)
        for shard_index in range(args.shards):
            shard_dir = shards_dir / f"shard_{shard_index:02d}"
            done = shard_dir / "DONE"
            if args.resume and done.exists():
                print(f"跳过已完成分片 {shard_index + 1}/{args.shards}")
                continue
            report = evaluate_full(
                graph, splits, shard_dir, args.budget, args.repeats, seed=17,
                use_llm=args.llm, max_questions=args.max_questions,
                time_budget_ms=args.time_budget_ms, mcts_iterations=args.mcts_iterations,
                llm_call_budget=args.llm_call_budget, shard_index=shard_index,
                shard_count=args.shards, prepared_models=(model, ga, model_stats), resume=args.resume,
            )
            done.write_text(json.dumps({"records": report["rows"]}), encoding="utf-8")
            print(f"完成分片 {shard_index + 1}/{args.shards}，记录 {report['rows']} 条")
        shard_files = [shards_dir / f"shard_{index:02d}" / "per_question.csv" for index in range(args.shards)]
        missing = [str(path) for path in shard_files if not path.exists()]
        if missing:
            print(f"分片未全部完成；可使用 --resume 继续。缺失 {len(missing)} 个分片。")
            return
        rows = merge_shards(shard_dirs, splits["test"][:args.max_questions], args.repeats)
        fieldnames = list(rows[0]) if rows else ["question_id", "method", "status"]
        with (output_dir / "per_question.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        summary = summarize(rows)
        (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _ablations(rows, output_dir / "ablations.csv")
        _plot_full(rows, output_dir / "figures")
        metadata.update(records=len(rows), status="complete", completed_at=datetime.now(timezone.utc).isoformat())
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"全分片合并完成：{len(rows)} 条记录；输出目录 {output_dir}")
        return
    questions = splits[args.split]
    question = next((row for row in questions if row["id"] == args.question), None)
    if question is None:
        raise SystemExit(f"题号不存在：{args.question}（split={args.split}）")
    methods = METHODS if args.method == "compare" else (args.method,)
    llm = LLMGuidance() if (args.llm or args.method == "llm_hybrid") else None
    model_path = ROOT / "results" / "path_value_model.json"
    model = PathValueModel.load(model_path) if model_path.exists() else None
    weights_path = ROOT / "results" / "ga_history.json"
    weights = json.loads(weights_path.read_text(encoding="utf-8")).get("weights") if weights_path.exists() else None
    print(question["question"])
    for method in methods:
        result = run_question(graph, question, method, args.budget, model, weights, 17, llm)
        payload = result.as_dict() if hasattr(result, "as_dict") else result
        print(f"\n[{method}] {payload['status']} hops={payload.get('hops')} expansions={payload.get('expansions')} steps={payload.get('steps')} time={payload.get('elapsed_ms', 0):.3f}ms")
        if method == "llm_hybrid":
            stats = payload.get("llm_stats") or {}
            print(f"  [llm] available={stats.get('available')} model={stats.get('model')} calls={stats.get('calls', 0)} failures={stats.get('failures', 0)} input_tokens={stats.get('input_tokens', 0)} output_tokens={stats.get('output_tokens', 0)} latency_ms={stats.get('latency_ms', 0.0):.3f} last_error={stats.get('last_error')}")
            print(f"  [llm] score_sources={payload.get('score_sources', [])} cost_status={stats.get('cost_status')}")
        for index, edge in enumerate(payload.get("path", []), 1):
            head, relation, tail = edge
            print(f"  {index}. {graph.label(head)} --[{relation}]--> {graph.label(tail)}")
        if payload.get("trace") and args.trace:
            (ROOT / "results" / f"trace_{question['id']}_{method}.json").write_text(json.dumps(payload["trace"], ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
