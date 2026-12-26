from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from multihop.evaluate import run_question, validate_path
from multihop.graph import build_graph
from run import DATA, ROOT, load_splits

METHODS = {"mcts": "MCTS", "astar": "A*", "bfs": "BFS", "astar_zero": "A*（零启发）"}
EXAMPLES = ("q01463", "q01464", "q01463_type_neg", "q01464_dead_end")
BUDGET = {"expansions": 20_000, "time_ms": 2_000, "iterations": 1_500}


def main():
    parser = argparse.ArgumentParser(description="启动多跳搜索本地演示")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    graph = build_graph(args.data)
    questions = {q["id"]: q for q in load_splits(graph)["test"]}
    ordered = sorted(questions, key=lambda key: EXAMPLES.index(key) if key in EXAMPLES else len(EXAMPLES))
    question_fields = ("id", "question", "start", "target_type", "relation_pattern", "expected_hops", "category")
    catalog = {"graph": graph.stats(), "methods": METHODS, "examples": list(EXAMPLES), "budget": BUDGET,
               "questions": [{key: questions[qid][key] for key in question_fields} for qid in ordered]}
    page = (ROOT / "presentation" / "index.html").read_bytes()

    def entity_label(entity):
        if entity and entity.startswith("Movie:"):
            return graph.movie_info.get(entity.split(":", 1)[1], {}).get("title", entity)
        return entity

    class Handler(BaseHTTPRequestHandler):
        def send_payload(self, status, payload, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self, status, value):
            payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_payload(status, payload, "application/json; charset=utf-8")

        def do_GET(self):
            port = self.server.server_port
            if self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"} or self.headers.get("Sec-Fetch-Site") == "cross-site":
                self.send_json(403, {"error": "仅允许本机页面访问。"})
                return
            request = urlsplit(self.path)
            if request.path == "/":
                self.send_payload(200, page, "text/html; charset=utf-8")
                return
            if request.path == "/api/catalog":
                self.send_json(200, catalog)
                return
            if request.path != "/api/search":
                self.send_json(404, {"error": "页面不存在。"})
                return
            params = parse_qs(request.query)
            qid, method = (params.get(key, [""])[0] for key in ("question", "method"))
            if qid not in questions or method not in METHODS:
                self.send_json(400, {"error": "请选择有效的测试题和搜索方法。"})
                return
            question = questions[qid]
            result = run_question(graph, question, method, BUDGET["expansions"], seed=17,
                                  time_budget_ms=BUDGET["time_ms"], mcts_iterations=BUDGET["iterations"])
            result = result.as_dict() if hasattr(result, "as_dict") else result
            found = result["status"] == "found"
            fields = ("status", "expansions", "elapsed_ms", "hops")
            self.send_json(200, {**{key: result[key] for key in fields},
                                 "answer": result["answer"] if found else None,
                                 "answer_label": entity_label(result["answer"]) if found else None,
                                 "path": [{"head": head, "head_label": entity_label(head), "relation": relation,
                                           "tail": tail, "tail_label": entity_label(tail)}
                                          for head, relation, tail in result["path"]] if found else [],
                                 "verified": validate_path(graph, question, result) if found else None})

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"本地演示：http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
