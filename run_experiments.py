from __future__ import annotations

import json
from pathlib import Path

from multihop.dataset import make_full_splits
from multihop.evaluate import evaluate_full
from multihop.graph import build_graph
from multihop.search import State, astar, exact_relation_heuristic, zero_heuristic
from run import load_base_questions

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent.parent / "ml-latest-small"


def main():
    graph = build_graph(DATA)
    questions = load_base_questions(graph)
    splits = make_full_splits(graph, questions, ROOT / "data")
    report = evaluate_full(graph, splits, ROOT / "results", budget=20000, repeats=5, seed=17,
                           use_llm=False)
    print(json.dumps({"questions": {key: len(value) for key, value in splits.items()},
                      "rows": report["rows"], "summary_rows": len(report["summary"])}, indent=2))


if __name__ == "__main__":
    main()
