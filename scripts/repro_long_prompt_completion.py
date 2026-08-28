#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproduce a single raw completion/tokenize request against the live local vLLM server."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


def _request(url: str, payload: dict[str, object], *, timeout_s: float) -> tuple[int, str]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer EMPTY",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return response.status, response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce a single long-prompt frontdoor request")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--line", type=int, default=1, help="1-based dataset line to use")
    parser.add_argument("--base-url", default="http://127.0.0.1:18081")
    parser.add_argument("--mode", choices=("completions", "tokenize"), default="completions")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    args = parser.parse_args(argv)

    lines = Path(args.dataset).read_text(encoding="utf-8").splitlines()
    if args.line <= 0 or args.line > len(lines):
        raise SystemExit(f"line out of range: {args.line}")
    entry = json.loads(lines[args.line - 1])
    prompt = str(entry["prompt"])
    cache_salt = str(entry.get("metadata", {}).get("scope") or "").strip() or None

    payload: dict[str, object] = {
        "model": "tinyllama-1.1b-chat",
    }
    if cache_salt:
        payload["cache_salt"] = cache_salt
    if args.mode == "tokenize":
        payload["text"] = prompt
        payload["add_special_tokens"] = False
        endpoint = "/tokenize"
    else:
        payload["prompt"] = prompt
        payload["max_tokens"] = 1
        payload["temperature"] = 0.0
        payload["stream"] = False
        endpoint = "/v1/completions"

    status, body = _request(
        args.base_url.rstrip("/") + endpoint,
        payload,
        timeout_s=args.timeout_s,
    )
    print(f"HTTP {status}")
    print(body)
    return 0 if status == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
