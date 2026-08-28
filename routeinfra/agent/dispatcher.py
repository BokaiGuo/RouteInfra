# SPDX-License-Identifier: Apache-2.0
"""Runtime dispatcher used by the standalone Node Agent."""

from __future__ import annotations

import socket
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from routeinfra.adapters import ManagedRuntimeAdapter, builtin_runtime_adapters
from routeinfra.contracts import ExecutionPlan
from routeinfra.core.data import InferenceRequest
from routeinfra.core.engines import get_engine_class
from routeinfra.core.engines.base import EngineAdapter, EngineRunConfig


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _prompt(payload: dict[str, Any]) -> str:
    messages = payload.get("messages") or []
    return "\n".join(
        f"{item.get('role', 'user')}: {item.get('content', '')}"
        for item in messages
        if isinstance(item, dict)
    )


class RuntimeDispatcher:
    def __init__(self, *, log_dir: str | Path = "./routeinfra-agent-logs") -> None:
        self.log_dir = Path(log_dir)
        self.external = builtin_runtime_adapters()

    def load(self, plan: ExecutionPlan) -> Any:
        engine_name = plan.profile.engine
        if engine_name in {"vllm", "sglang", "tensorrt_llm"}:
            adapter = self.external[engine_name]
            if not isinstance(adapter, ManagedRuntimeAdapter):
                raise RuntimeError(f"runtime {engine_name} has no managed-server adapter")
            probe = adapter.probe()
            if probe.failure_code is not None:
                raise RuntimeError(f"runtime probe failed: {probe.failure_code.value}: {probe.detail}")
            port = _free_port()
            adapter.start(
                plan.model,
                plan.profile,
                port=port,
                log_path=self.log_dir / f"{engine_name}-{uuid4().hex[:8]}.log",
            )
            adapter.wait_ready(float(plan.profile.options.get("load_timeout_s") or 300.0))
            adapter.generate_smoke(plan.model.variant_id)
            return adapter

        engine_cls = get_engine_class(engine_name)
        if engine_cls is None:
            raise RuntimeError(f"no in-process engine adapter for {engine_name}")
        options = dict(plan.profile.options)
        config = EngineRunConfig(
            engine=engine_name,
            model_path=str(options.get("model_path") or plan.model.model_id),
            tokenizer_path=options.get("tokenizer_path"),
            dtype=plan.model.dtype,
            device=plan.profile.device_kind,
            max_new_tokens=int(options.get("max_new_tokens") or 128),
            temperature=float(options.get("temperature") or 0.0),
            top_p=float(options.get("top_p") or 1.0),
            extra=options,
        )
        engine = engine_cls(config)
        engine.setup()
        return engine

    def invoke(self, runtime: Any, payload: dict[str, Any]) -> dict[str, Any]:
        sanitized = dict(payload)
        sanitized.pop("route_plan", None)
        if isinstance(runtime, ManagedRuntimeAdapter):
            return runtime.chat(sanitized)
        if not isinstance(runtime, EngineAdapter):
            raise RuntimeError("loaded runtime does not implement a RouteInfra adapter")
        prompt = _prompt(payload)
        max_tokens = max(1, int(payload.get("max_tokens") or runtime.config.max_new_tokens))
        started = time.time()
        result = runtime.generate(
            [
                InferenceRequest(
                    prompt=prompt,
                    input_len=max(1, len(prompt.split())),
                    output_len=max_tokens,
                    request_id=str(payload.get("request_id") or f"chat-{uuid4().hex}"),
                )
            ]
        )
        return {
            "id": f"chatcmpl-{uuid4().hex}",
            "object": "chat.completion",
            "created": int(started),
            "model": runtime.config.model_path,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.outputs[0]},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": result.input_tokens[0],
                "completion_tokens": result.output_tokens[0],
                "total_tokens": result.input_tokens[0] + result.output_tokens[0],
            },
        }

    @staticmethod
    def unload(runtime: Any) -> None:
        if isinstance(runtime, ManagedRuntimeAdapter):
            runtime.stop()
        elif isinstance(runtime, EngineAdapter):
            runtime.teardown()
