from __future__ import annotations

import argparse
import json
from pathlib import Path

from multihop.graph import build_graph
from multihop.dataset import validate_gold_paths
from run import load_splits

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent.parent / "ml-latest-small"


def main():
    parser = argparse.ArgumentParser(description="导出真实搜索过程树的 DOT 可视化")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--question", default="q01")
    parser.add_argument("--method", default="hybrid")
    parser.add_argument("--split", default="test", choices=("train", "valid", "test"))
    parser.add_argument("--budget", type=int, default=100000)
    args = parser.parse_args()
    graph = build_graph(args.data)
    question = next(q for q in load_splits(graph)[args.split] if q["id"] == args.question)
    from multihop.evaluate import run_question
    model_path = ROOT / "results" / "path_value_model.json"
    from multihop.path_value_model import PathValueModel
    model = PathValueModel.load(model_path) if model_path.exists() else None
    result = run_question(graph, question, args.method, args.budget, classifier=model)
    payload = result.as_dict() if hasattr(result, "as_dict") else result
    lines = ["digraph search {", "rankdir=LR;", "node [shape=box];"]
    nodes = {question["start"]: "n0"}
    for index, event in enumerate(payload.get("trace", []), 1):
        entity = event.get("entity", event.get("leaf", "unknown"))
        node_id = f"n{index}"
        nodes.setdefault(entity, node_id)
        if event.get("event") == "rejected":
            label = f"{entity}\\nREJECT: {event.get('reason', '')}"
            color = "red"
        else:
            label = f"{entity}\\nscore={event.get('priority', event.get('reward', 'n/a'))}"
            color = "green"
        lines.append(f'{node_id} [label="{label}", color="{color}"];')
    parent = question["start"]
    for index, edge in enumerate(payload.get("path", [])):
        head, relation, tail = edge
        hid = nodes.setdefault(head, f"p{index}")
        tid = nodes.setdefault(tail, f"p{index+1}")
        lines.append(f'{hid} -> {tid} [label="{relation}", penwidth=3, color="blue"];')
        parent = tail
    lines.append("}")
    output = ROOT / "results" / f"search_{args.question}_{args.method}.dot"
    output.write_text("\n".join(lines), encoding="utf-8")
    (ROOT / "results" / f"search_{args.question}_{args.method}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
