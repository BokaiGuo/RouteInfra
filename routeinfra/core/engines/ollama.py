# SPDX-License-Identifier: Apache-2.0
"""Ollama adapter for RouteInfra routes to an already-running local model."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Sequence
from urllib.request import ProxyHandler, Request, build_opener

from routeinfra.core.data import InferenceRequest
from routeinfra.core.runtime_metrics import RequestRunMetrics

from .base import EngineAdapter, EngineRunResult
from .registry import register_engine

DEFAULT_OLLAMA_ENDPOINT = "http://127.0.0.1:11434"


def _post_json(endpoint: str, payload: Dict[str, Any], timeout_s: float) -> Dict[str, Any]:
    """Issue a JSON request without leaking localhost traffic through a proxy."""
    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = build_opener(ProxyHandler({}))
    with opener.open(request, timeout=timeout_s) as response:
        body = json.loads(response.read().decode("utf-8"))
    if not isinstance(body, dict):
        raise RuntimeError("Ollama returned a non-object response")
    return body


@register_engine("ollama")
class OllamaEngine(EngineAdapter):
    """Use Ollama's local API without loading a second model copy in-process."""

    engine_name = "ollama"

    def __init__(self, config) -> None:
        super().__init__(config)
        extra = config.extra or {}
        self.endpoint = str(extra.get("ollama_endpoint") or DEFAULT_OLLAMA_ENDPOINT).rstrip("/")
        self.timeout_s = float(extra.get("ollama_timeout_s") or 120.0)

    def load_tokenizer(self) -> None:
        # Ollama owns tokenization. Token counts are reported by its response.
        self.tokenizer = None

    def load_model(self) -> None:
        # The model lifecycle is owned by the Ollama daemon. RouteInfra's
        # discovery gate decides whether a cold route is permitted.
        self.model = self.config.model_path.removeprefix("ollama://")

    def generate(self, requests: Sequence[InferenceRequest]) -> EngineRunResult:
        outputs: list[str] = []
        input_tokens: list[int] = []
        output_tokens: list[int] = []
        request_metrics: list[RequestRunMetrics] = []
        started = time.perf_counter()
        model_name = str(self.model or self.config.model_path).removeprefix("ollama://")

        for index, request in enumerate(requests):
            request_start = time.perf_counter()
            max_tokens = min(
                max(1, int(request.output_len)),
                max(1, int(self.config.max_new_tokens)),
            )
            payload = {
                "model": model_name,
                "prompt": request.prompt,
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": float(self.config.temperature),
                    "top_p": float(self.config.top_p),
                },
            }
            response = _post_json(
                f"{self.endpoint}/api/generate",
                payload,
                self.timeout_s,
            )
            latency_ms = (time.perf_counter() - request_start) * 1000.0
            prompt_tokens = int(response.get("prompt_eval_count") or request.input_len)
            completion_tokens = int(response.get("eval_count") or 0)
            request_id = request.request_id or f"ollama-{index}"
            outputs.append(str(response.get("response") or ""))
            input_tokens.append(prompt_tokens)
            output_tokens.append(completion_tokens)
            request_metrics.append(
                RequestRunMetrics(
                    request_id=request_id,
                    ttft_ms=latency_ms,
                    run_latency_ms=latency_ms,
                    latency_ms=latency_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    finish_reason="stop" if response.get("done", True) else "length",
                    scheduler_state="finished",
                    scheduler_state_reason="ollama.generate",
                )
            )

        return EngineRunResult(
            elapsed_time=time.perf_counter() - started,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            outputs=outputs,
            metadata={
                "execution_mode": "ollama",
                "inference_backend": "llama.cpp",
                "operator": "ollama.generate",
                "ollama_endpoint": self.endpoint,
            },
            request_metrics=request_metrics,
        )
