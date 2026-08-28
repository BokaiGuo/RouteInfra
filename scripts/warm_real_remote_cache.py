#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Warm a live remote KV backend by replaying benchmark prompts through vLLM/OpenAI."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from routeinfra.core.data import load_requests_from_file  # noqa: E402


def _post_json(url: str, payload: dict[str, Any], *, api_key: str | None, timeout_s: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return json.loads(response.read().decode("utf-8"))


def _build_payload(
    *,
    mode: str,
    model: str,
    prompt: str,
    max_tokens: int,
    cache_salt: str | None,
) -> dict[str, Any]:
    payload: dict[str, Any]
    if mode == "chat":
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
    else:
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
    if cache_salt:
        payload["cache_salt"] = cache_salt
    return payload


def warm_remote_cache(
    *,
    dataset_path: str,
    base_url: str,
    model: str,
    output_path: str | None,
    api_key: str | None,
    max_tokens: int,
    request_timeout_s: float,
    limit: int | None,
    mode: str,
) -> dict[str, Any]:
    requests = load_requests_from_file(dataset_path, num_samples=limit)
    normalized_mode = mode.strip().lower()
    if normalized_mode not in {"completions", "chat"}:
        raise ValueError(f"unsupported warmup mode: {mode}")
    endpoint = base_url.rstrip("/") + ("/v1/chat/completions" if normalized_mode == "chat" else "/v1/completions")
    results: list[dict[str, Any]] = []
    for req in requests:
        metadata = dict(req.metadata or {})
        cache_salt = str(metadata.get("scope") or "").strip() or None
        payload = _build_payload(
            mode=normalized_mode,
            model=model,
            prompt=req.prompt,
            max_tokens=max_tokens,
            cache_salt=cache_salt,
        )
        response = _post_json(
            endpoint,
            payload,
            api_key=api_key,
            timeout_s=request_timeout_s,
        )
        choices = response.get("choices") or []
        first_choice = choices[0] if choices else {}
        usage = response.get("usage") or {}
        results.append(
            {
                "request_id": req.request_id,
                "cache_salt": cache_salt,
                "finish_reason": first_choice.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }
        )

    summary = {
        "dataset_path": str(Path(dataset_path).resolve(strict=False)),
        "base_url": base_url,
        "endpoint": endpoint,
        "mode": normalized_mode,
        "model": model,
        "request_count": len(results),
        "max_tokens": max_tokens,
        "results": results,
    }
    if output_path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Warm a live remote KV backend via vLLM OpenAI-compatible API")
    parser.add_argument("--dataset", required=True, help="Dataset path used for warmup")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible server base URL")
    parser.add_argument("--model", required=True, help="Served model name")
    parser.add_argument("--output", default=None, help="Optional JSON summary path")
    parser.add_argument("--api-key", default=None, help="Optional OpenAI-compatible API key")
    parser.add_argument("--max-tokens", type=int, default=1, help="Completion length used for warmup calls")
    parser.add_argument("--request-timeout-s", type=float, default=60.0, help="Per-request timeout in seconds")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of warmup prompts")
    parser.add_argument(
        "--mode",
        choices=("chat", "completions"),
        default="completions",
        help="OpenAI-compatible endpoint shape used for warmup requests",
    )
    args = parser.parse_args(argv)

    try:
        summary = warm_remote_cache(
            dataset_path=args.dataset,
            base_url=args.base_url,
            model=args.model,
            output_path=args.output,
            api_key=args.api_key,
            max_tokens=args.max_tokens,
            request_timeout_s=args.request_timeout_s,
            limit=args.limit,
            mode=args.mode,
        )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"warmup HTTP {exc.code}: {detail}") from exc
    except Exception as exc:
        raise SystemExit(f"warmup failed: {exc}") from exc

    print(f"Warmed requests: {summary['request_count']}")
    if args.output:
        print(f"Summary JSON: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
