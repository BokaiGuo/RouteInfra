#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Probe prompt-length thresholds for vLLM OpenAI-compatible endpoints."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


def _post(base_url: str, path: str, payload: dict[str, object], timeout_s: float) -> int:
    request = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer EMPTY",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


def _probe(base_url: str, path: str, prompt: str, cache_salt: str | None, timeout_s: float) -> int:
    payload: dict[str, object] = {
        "model": "tinyllama-1.1b-chat",
    }
    if cache_salt:
        payload["cache_salt"] = cache_salt
    if path == "/tokenize":
        payload["text"] = prompt
        payload["add_special_tokens"] = False
    else:
        payload["prompt"] = prompt
        payload["max_tokens"] = 1
        payload["temperature"] = 0.0
        payload["stream"] = False
    return _post(base_url, path, payload, timeout_s)


def _find_threshold(base_url: str, path: str, prompt: str, cache_salt: str | None, timeout_s: float) -> dict[str, int | None]:
    lo, hi = 1, len(prompt)
    last_ok = 0
    first_fail: int | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        code = _probe(base_url, path, prompt[:mid], cache_salt, timeout_s)
        print(f"{path} probe_chars={mid} code={code}")
        if code == 200:
            last_ok = mid
            lo = mid + 1
        else:
            first_fail = mid
            hi = mid - 1
    return {
        "last_ok": last_ok,
        "first_fail": first_fail,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Binary-search vLLM prompt-length threshold for /tokenize and /v1/completions")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--line", type=int, default=1, help="1-based line number from the dataset")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--timeout-s", type=float, default=60.0)
    args = parser.parse_args(argv)

    lines = Path(args.dataset).read_text(encoding="utf-8").splitlines()
    if args.line <= 0 or args.line > len(lines):
        raise SystemExit(f"line out of range: {args.line}")
    entry = json.loads(lines[args.line - 1])
    prompt = str(entry["prompt"])
    cache_salt = str(entry.get("metadata", {}).get("scope") or "").strip() or None

    print(f"prompt_chars={len(prompt)} cache_salt={cache_salt or 'none'}")
    for path in ("/tokenize", "/v1/completions"):
        result = _find_threshold(args.base_url, path, prompt, cache_salt, args.timeout_s)
        print(f"{path} last_ok={result['last_ok']} first_fail={result['first_fail']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
