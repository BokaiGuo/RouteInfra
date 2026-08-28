# SPDX-License-Identifier: Apache-2.0
"""Trace helpers for diagnosing vLLM OpenAI frontdoor failures."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_LOCK = threading.Lock()
_INSTALLED = False


def _trace_enabled() -> bool:
    return str(os.getenv("ROUTEINFRA_VLLM_FRONTDOOR_TRACE", "0")).strip().lower() not in {
        "",
        "0",
        "false",
        "no",
    }


def _trace_path() -> Path:
    raw = os.getenv(
        "ROUTEINFRA_VLLM_FRONTDOOR_TRACE_PATH",
        "/tmp/vllm_frontdoor_trace.jsonl",
    )
    return Path(raw)


def _digest_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _safe_preview(value: str, limit: int = 120) -> str:
    normalized = value.replace("\n", "\\n")
    if len(normalized) <= limit:
        return normalized
    return normalized[:limit] + "..."


def _summarize_scalar(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _summarize_value(value: Any, *, depth: int = 0, max_items: int = 3) -> Any:
    if depth >= 2:
        return {
            "type": type(value).__name__,
            "repr": repr(value)[:200],
        }
    if isinstance(value, str):
        return {
            "type": "str",
            "chars": len(value),
            "digest": _digest_text(value),
            "preview": _safe_preview(value),
        }
    if isinstance(value, bytes):
        return {
            "type": "bytes",
            "bytes": len(value),
            "digest": hashlib.sha256(value).hexdigest()[:16],
        }
    if isinstance(value, dict):
        items = list(value.items())
        return {
            "type": "dict",
            "size": len(items),
            "keys": [str(key) for key, _ in items[: max_items * 2]],
            "sample": {
                str(key): _summarize_value(item, depth=depth + 1, max_items=max_items)
                for key, item in items[:max_items]
            },
        }
    if isinstance(value, (list, tuple)):
        return {
            "type": type(value).__name__,
            "size": len(value),
            "sample": [
                _summarize_value(item, depth=depth + 1, max_items=max_items)
                for item in list(value)[:max_items]
            ],
        }
    if hasattr(value, "model_dump"):
        try:
            dumped = value.model_dump()
        except Exception:
            dumped = None
        return {
            "type": type(value).__name__,
            "model_dump": _summarize_value(dumped, depth=depth + 1, max_items=max_items),
        }
    if hasattr(value, "__dict__"):
        raw_dict = {
            key: item
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
        if raw_dict:
            return {
                "type": type(value).__name__,
                "attrs": _summarize_value(raw_dict, depth=depth + 1, max_items=max_items),
            }
    return {
        "type": type(value).__name__,
        "repr": repr(value)[:200],
    }


def _summarize_request(request: Any) -> dict[str, Any]:
    fields = [
        "model",
        "request_id",
        "cache_salt",
        "stream",
        "max_tokens",
        "temperature",
        "add_special_tokens",
        "truncate_prompt_tokens",
    ]
    summary = {
        field: _summarize_scalar(getattr(request, field, None))
        for field in fields
        if hasattr(request, field)
    }
    if hasattr(request, "prompt"):
        summary["prompt"] = _summarize_value(getattr(request, "prompt"))
    if hasattr(request, "text"):
        summary["text"] = _summarize_value(getattr(request, "text"))
    return summary


def _summarize_tok_params(tok_params: Any) -> dict[str, Any]:
    if tok_params is None:
        return {"type": "none"}
    result = {
        "type": type(tok_params).__name__,
    }
    for key in (
        "max_total_tokens",
        "max_output_tokens",
        "truncate_prompt_tokens",
        "add_special_tokens",
        "needs_detokenization",
    ):
        if hasattr(tok_params, key):
            result[key] = _summarize_scalar(getattr(tok_params, key))
    return result


def _summarize_engine_inputs(extract_prompt_components: Any, model_config: Any, engine_inputs: list[Any]) -> dict[str, Any]:
    sample: list[dict[str, Any]] = []
    for item in engine_inputs[:3]:
        try:
            prompt_components = extract_prompt_components(model_config, item)
            token_ids = list(prompt_components.token_ids or [])
            sample.append(
                {
                    "token_count": len(token_ids),
                    "token_prefix": token_ids[:16],
                }
            )
        except Exception as exc:
            sample.append(
                {
                    "error": f"{type(exc).__name__}: {exc}",
                    "raw": _summarize_value(item),
                }
            )
    return {
        "count": len(engine_inputs),
        "sample": sample,
    }


def _write_event(event_type: str, payload: dict[str, Any]) -> None:
    path = _trace_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "event_type": event_type,
        "payload": payload,
    }
    with _LOCK:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")


def _scope_headers(scope: Any) -> dict[str, str]:
    headers = {}
    for key, value in (scope.get("headers") or []):
        try:
            headers[key.decode("latin1").lower()] = value.decode("latin1")
        except Exception:
            continue
    return headers


def _summarize_scope(scope: Any) -> dict[str, Any]:
    headers = _scope_headers(scope or {})
    return {
        "type": scope.get("type"),
        "path": scope.get("path"),
        "method": scope.get("method"),
        "query_string": (
            scope.get("query_string", b"").decode("latin1", errors="replace")
            if isinstance(scope.get("query_string"), (bytes, bytearray))
            else scope.get("query_string")
        ),
        "content_length": headers.get("content-length"),
        "content_type": headers.get("content-type"),
    }


def install() -> None:
    global _INSTALLED
    if _INSTALLED or not _trace_enabled():
        return

    from vllm.entrypoints.openai import api_server as openai_api_server
    from vllm.entrypoints.openai import utils as openai_utils
    from vllm.entrypoints.openai.completion import api_router as completion_api_router
    from vllm.entrypoints.openai.completion import serving as completion_serving
    from vllm.entrypoints.serve.render import serving as render_serving
    from vllm.entrypoints.serve.tokenize import api_router as tokenize_api_router
    from vllm.entrypoints.serve.tokenize import serving as tokenize_serving
    from vllm.renderers import base as renderer_base
    from uvicorn.protocols.http import h11_impl as uvicorn_h11_impl
    from uvicorn.protocols.http import httptools_impl as uvicorn_httptools_impl

    extract_prompt_components = render_serving.extract_prompt_components
    OpenAIServingCompletion = completion_serving.OpenAIServingCompletion
    OpenAIServingRender = render_serving.OpenAIServingRender
    OpenAIServingTokenization = tokenize_serving.OpenAIServingTokenization
    BaseRenderer = renderer_base.BaseRenderer

    original_build_app = openai_api_server.build_app
    original_create_completion = OpenAIServingCompletion.create_completion
    original_preprocess_completion = OpenAIServingRender.preprocess_completion
    original_preprocess_cmpl = OpenAIServingRender.preprocess_cmpl
    original_render_cmpl_async = BaseRenderer.render_cmpl_async
    original_create_tokenize = OpenAIServingTokenization.create_tokenize
    original_validate_json_request = openai_utils.validate_json_request
    original_h11_run_asgi = uvicorn_h11_impl.RequestResponseCycle.run_asgi
    original_httptools_run_asgi = uvicorn_httptools_impl.RequestResponseCycle.run_asgi

    class TraceASGIMiddleware:
        def __init__(self, app):
            self.app = app
            self.state = getattr(app, "state", None)

        def __getattr__(self, name: str) -> Any:
            return getattr(self.app, name)

        async def __call__(self, scope, receive, send):
            context = {
                "fn": "asgi_middleware",
                "scope": _summarize_scope(scope),
            }
            _write_event("enter", context)
            try:
                result = await self.app(scope, receive, send)
                _write_event("exit", {**context, "result": _summarize_value(result)})
                return result
            except Exception as exc:
                _write_event(
                    "exception",
                    {
                        **context,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    },
                )
                raise

    def traced_build_app(*args, **kwargs):
        app = original_build_app(*args, **kwargs)
        wrapped = TraceASGIMiddleware(app)
        _write_event(
            "build_app_wrapped",
            {
                "app_type": type(app).__name__,
            },
        )
        return wrapped

    async def traced_h11_run_asgi(self, app):
        context = {
            "fn": "uvicorn.h11.run_asgi",
            "scope": _summarize_scope(getattr(self, "scope", {})),
        }
        _write_event("enter", context)
        try:
            result = await original_h11_run_asgi(self, app)
            _write_event("exit", {**context, "result": _summarize_value(result)})
            return result
        except Exception as exc:
            _write_event(
                "exception",
                {
                    **context,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            raise

    async def traced_httptools_run_asgi(self, app):
        context = {
            "fn": "uvicorn.httptools.run_asgi",
            "scope": _summarize_scope(getattr(self, "scope", {})),
        }
        _write_event("enter", context)
        try:
            result = await original_httptools_run_asgi(self, app)
            _write_event("exit", {**context, "result": _summarize_value(result)})
            return result
        except Exception as exc:
            _write_event(
                "exception",
                {
                    **context,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            raise

    async def traced_validate_json_request(raw_request):
        context = {
            "fn": "validate_json_request",
            "headers": {
                "content_type": raw_request.headers.get("content-type"),
                "content_length": raw_request.headers.get("content-length"),
            },
            "path": getattr(getattr(raw_request, "url", None), "path", None),
            "method": getattr(raw_request, "method", None),
        }
        _write_event("enter", context)
        try:
            result = await original_validate_json_request(raw_request)
            _write_event("exit", {**context, "result": _summarize_value(result)})
            return result
        except Exception as exc:
            _write_event(
                "exception",
                {
                    **context,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            raise

    async def traced_create_completion(self, request, raw_request=None):
        context = {
            "fn": "create_completion",
            "request": _summarize_request(request),
        }
        _write_event("enter", context)
        try:
            result = await original_create_completion(self, request, raw_request)
            _write_event(
                "exit",
                {
                    **context,
                    "result": _summarize_value(result),
                },
            )
            return result
        except Exception as exc:
            _write_event(
                "exception",
                {
                    **context,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            raise

    async def traced_create_tokenize(self, request, raw_request):
        context = {
            "fn": "create_tokenize",
            "request": _summarize_request(request),
        }
        _write_event("enter", context)
        try:
            result = await original_create_tokenize(self, request, raw_request)
            _write_event(
                "exit",
                {
                    **context,
                    "result": _summarize_value(result),
                },
            )
            return result
        except Exception as exc:
            _write_event(
                "exception",
                {
                    **context,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            raise

    async def traced_preprocess_completion(self, request, prompt_input, prompt_embeds):
        context = {
            "fn": "preprocess_completion",
            "request": _summarize_request(request),
            "prompt_input": _summarize_value(prompt_input),
            "prompt_embeds": _summarize_value(prompt_embeds),
        }
        _write_event("enter", context)
        try:
            engine_inputs = await original_preprocess_completion(
                self,
                request,
                prompt_input,
                prompt_embeds,
            )
            _write_event(
                "exit",
                {
                    **context,
                    "engine_inputs": _summarize_engine_inputs(
                        extract_prompt_components,
                        self.model_config,
                        engine_inputs,
                    ),
                },
            )
            return engine_inputs
        except Exception as exc:
            _write_event(
                "exception",
                {
                    **context,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            raise

    async def traced_preprocess_cmpl(self, request, prompts):
        context = {
            "fn": "preprocess_cmpl",
            "request": _summarize_request(request),
            "prompts": _summarize_value(prompts),
        }
        _write_event("enter", context)
        try:
            renderer = self.renderer
            model_config = self.model_config
            parsed_prompts = [
                (
                    prompt
                    if isinstance(prompt, bytes)
                    else render_serving.parse_model_prompt(model_config, prompt)
                )
                for prompt in prompts
            ]
            tok_params = request.build_tok_params(model_config)
            prompt_extras = {
                key: value
                for key in ("mm_processor_kwargs", "cache_salt")
                if (value := getattr(request, key, None)) is not None
            }
            _write_event(
                "checkpoint",
                {
                    **context,
                    "parsed_prompts": _summarize_value(parsed_prompts),
                    "tok_params": _summarize_tok_params(tok_params),
                    "prompt_extras": _summarize_value(prompt_extras),
                },
            )
            engine_inputs = await renderer.render_cmpl_async(
                parsed_prompts,
                tok_params,
                prompt_extras=prompt_extras,
            )
            _write_event(
                "exit",
                {
                    **context,
                    "engine_inputs": _summarize_engine_inputs(
                        extract_prompt_components,
                        self.model_config,
                        engine_inputs,
                    ),
                },
            )
            return engine_inputs
        except Exception as exc:
            _write_event(
                "exception",
                {
                    **context,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            raise

    async def traced_render_cmpl_async(self, prompts, tok_params=None, *, prompt_extras=None):
        context = {
            "fn": "render_cmpl_async",
            "prompts": _summarize_value(prompts),
            "tok_params": _summarize_tok_params(tok_params),
            "prompt_extras": _summarize_value(prompt_extras),
        }
        _write_event("enter", context)
        try:
            arrival_time = time.time()
            if tok_params is None:
                tok_params = self.default_cmpl_tok_params
            dict_prompts = await self.render_prompts_async(prompts)
            _write_event(
                "checkpoint",
                {
                    **context,
                    "stage": "render_prompts_async",
                    "dict_prompts": _summarize_value(dict_prompts),
                },
            )
            tok_prompts = await self.tokenize_prompts_async(dict_prompts, tok_params)
            _write_event(
                "checkpoint",
                {
                    **context,
                    "stage": "tokenize_prompts_async",
                    "tok_prompts": _summarize_value(tok_prompts),
                },
            )
            self._apply_prompt_extras(tok_prompts, prompt_extras)
            engine_inputs = await asyncio.gather(
                *(self.process_for_engine_async(prompt, arrival_time) for prompt in tok_prompts)
            )
            _write_event(
                "exit",
                {
                    **context,
                    "engine_inputs": _summarize_value(engine_inputs),
                },
            )
            return engine_inputs
        except Exception as exc:
            _write_event(
                "exception",
                {
                    **context,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            raise

    openai_api_server.build_app = traced_build_app
    openai_utils.validate_json_request = traced_validate_json_request
    uvicorn_h11_impl.RequestResponseCycle.run_asgi = traced_h11_run_asgi
    uvicorn_httptools_impl.RequestResponseCycle.run_asgi = traced_httptools_run_asgi
    OpenAIServingCompletion.create_completion = traced_create_completion
    OpenAIServingTokenization.create_tokenize = traced_create_tokenize
    OpenAIServingRender.preprocess_completion = traced_preprocess_completion
    OpenAIServingRender.preprocess_cmpl = traced_preprocess_cmpl
    BaseRenderer.render_cmpl_async = traced_render_cmpl_async
    _INSTALLED = True
    _write_event(
        "installed",
        {
            "trace_path": str(_trace_path()),
        },
    )
