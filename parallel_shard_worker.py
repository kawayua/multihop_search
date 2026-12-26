from __future__ import annotations

import argparse
import json
from pathlib import Path

from multihop.dataset import make_full_splits
from multihop.evaluate import evaluate_full
from multihop.graph import build_graph
from multihop.path_value_model import PathValueModel

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT.parent.parent / "ml-latest-small"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=10)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    graph = build_graph(args.data)
    splits = make_full_splits(graph, None, ROOT / "data", seed=41)
    model = PathValueModel.load(args.result_dir / "path_value_model.json")
    ga = json.loads((args.result_dir / "ga_history.json").read_text(encoding="utf-8"))
    stats = json.loads((args.result_dir / "model_validation.json").read_text(encoding="utf-8"))
    shard_dir = args.result_dir / "shards" / f"shard_{args.shard:02d}"
    report = evaluate_full(
        graph, splits, shard_dir, budget=20_000, repeats=5, seed=17,
        use_llm=False, time_budget_ms=2_000, mcts_iterations=1_500,
        llm_call_budget=32, shard_index=args.shard, shard_count=args.shards,
        prepared_models=(model, ga, stats), resume=True,
    )
    (shard_dir / "DONE").write_text(json.dumps({"records": report["rows"]}), encoding="utf-8")
    print(f"completed shard={args.shard} records={report['rows']}", flush=True)


if __name__ == "__main__":
    main()
