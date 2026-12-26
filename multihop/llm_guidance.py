from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .graph import KnowledgeGraph
from .search import State


@dataclass
class LLMStats:
    calls: int = 0
    failures: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost: float | None = None


class LLMGuidance:
    def __init__(self, model: str | None = None, endpoint: str | None = None,
                 timeout: float = 8.0, retries: int = 1, temperature: float = 0.0,
                 max_calls: int = 10_000):
        self.model = model or os.getenv("MULTIHOP_LLM_MODEL", "测试deepseek-v4.1-flash-1214")
        configured_endpoint = endpoint or os.getenv(
            "MULTIHOP_LLM_ENDPOINT",
            "https://ws-gr0fiv0d95lv20nj.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        )
        self.endpoint = configured_endpoint.rstrip("/")
        if not self.endpoint.endswith("/chat/completions"):
            self.endpoint += "/chat/completions"
        self.api_key = os.getenv("MULTIHOP_LLM_API_KEY")
        self.timeout = timeout
        self.retries = retries
        self.temperature = temperature
        self.max_calls = max_calls
        self.call_budget_exhausted = False
        self.stats = LLMStats()
        self.last_error: str | None = None
        self.prompt_version = "node-score-v1"

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def score(self, graph: KnowledgeGraph, question: dict, state: State) -> tuple[float, str]:
        if not self.available:
            return 0.0, "llm_unavailable_no_key"
        if self.stats.calls >= self.max_calls:
            self.call_budget_exhausted = True
            self.last_error = "call_budget_exhausted"
            return 0.0, "llm_call_budget_exhausted"
        candidate_edges = [list(edge) for edge in graph.neighbors(state.entity)]
        payload = {"question": question["question"], "start": question["start"],
                   "relation_pattern": question["relation_pattern"], "path": [list(e) for e in state.path],
                   "candidate_edges": candidate_edges,
                   "instruction": "Return JSON with score in [0,1] for this search node only. Never answer the question."}
        body = json.dumps({"model": self.model, "temperature": self.temperature,
                           "messages": [{"role": "system", "content": "Score graph search node potential. Output JSON only."},
                                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                           "response_format": {"type": "json_object"}}).encode()
        request = urllib.request.Request(self.endpoint, data=body,
                                         headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        for _ in range(self.retries + 1):
            self.stats.calls += 1
            started = time.perf_counter()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode())
                self.stats.latency_ms += (time.perf_counter() - started) * 1000
                usage = data.get("usage", {})
                self.stats.input_tokens += int(usage.get("prompt_tokens", 0))
                self.stats.output_tokens += int(usage.get("completion_tokens", 0))
                content = data["choices"][0]["message"]["content"]
                score = float(json.loads(content)["score"])
                if not 0 <= score <= 1:
                    raise ValueError("score out of range")
                return score, "llm_node_score"
            except urllib.error.HTTPError as error:
                self.stats.failures += 1
                self.last_error = f"http_{error.code}"
                try:
                    error.read()
                except OSError:
                    pass
            except (urllib.error.URLError, TimeoutError) as error:
                self.stats.failures += 1
                self.last_error = type(error).__name__
            except (KeyError, ValueError, json.JSONDecodeError) as error:
                self.stats.failures += 1
                self.last_error = f"invalid_response:{type(error).__name__}"
        return 0.0, "llm_fallback_after_failure"

    def explain_verified_path(self, graph: KnowledgeGraph, path: list[tuple[str, str, str]]) -> str:
        return "；".join(f"{graph.label(h)} 经由 {r} 到达 {graph.label(t)}" for h, r, t in path)

    def stats_dict(self) -> dict:
        return {**self.stats.__dict__, "model": self.model, "prompt_version": self.prompt_version,
                "available": self.available, "last_error": self.last_error, "cost_status": "not_priced"}
