#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cross-check recorded turns against issued messages and llama.cpp token accounting."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit_turns(trace, events, tokenize, context):
    issued = [r for r in events if r["event_type"] == "sample.issued"]
    completed = [r for r in events if r["event_type"] == "sample.complete"]
    expected = [r for r in trace if r["role"] in {"user", "tool"}]

    def identities(rows):
        return [(r["conversation_id"], r["turn"]) for r in rows]

    if not expected or not identities(expected) == identities(issued) == identities(completed):
        raise ValueError("missing, extra or reordered turns")
    expected_tools = []
    expected_users = []
    result = []
    for source, send, done in zip(expected, issued, completed, strict=True):
        if send["sample_uuid"] != done["sample_uuid"]:
            raise ValueError("response identity mismatch")
        if source["role"] == "user":
            expected_users.append(source["content"])
        else:
            expected_tools.extend((r["tool_call_id"], r["content"])
                                  for r in source["tool_results"])
        # Positional event schema from the pinned MLCommons revision.
        messages, tools = send["data"][3:5]
        ids = tokenize(messages, tools)
        reported = done["prompt_tokens"]
        result.append({
            "turn": source["turn"],
            "recorded_tool_history_matches": expected_tools == [
                (r["tool_call_id"], r["content"]) for r in messages if r["role"] == "tool"
            ],
            "recorded_user_history_matches": expected_users == [
                r["content"] for r in messages if r["role"] == "user"
            ],
            "rendered_prompt_tokens": len(ids),
            "rendered_token_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "reported_prompt_tokens": reported,
            "completion_tokens": done["completion_tokens"],
            "prompt_count_matches": len(ids) == reported,
            "context_has_1024_token_headroom": len(ids) + 1024 <= context,
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    args = parser.parse_args()
    parsed = urlsplit(args.endpoint)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
            or parsed.username is not None or parsed.path not in {"", "/"}
            or parsed.query or parsed.fragment):
        parser.error("use a local HTTP endpoint root")
    if json.loads((args.run / "protocol.json").read_text())["endpoint"] != args.endpoint:
        parser.error("audit endpoint must match the run protocol")
    opener = build_opener(ProxyHandler({}))

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = Request(args.endpoint.rstrip("/") + path, data,
                          {"Content-Type": "application/json"})
        with opener.open(request, timeout=15) as response:
            return json.load(response)

    def tokenize(messages, tools):
        payload = {"messages": messages, "tools": tools}
        rendered = call("/apply-template", payload)["prompt"]
        return call("/tokenize", {"content": rendered, "add_special": True,
                                  "parse_special": True})["tokens"]

    context = call("/props")["default_generation_settings"]["n_ctx"]
    turns = audit_turns(read_rows(args.run / "trajectory.jsonl"),
                        read_rows(args.run / "report/events.jsonl"), tokenize, context)
    tool_history_pass = all(row["recorded_tool_history_matches"] for row in turns)
    user_history_pass = all(row["recorded_user_history_matches"] for row in turns)
    counts_pass = all(row["prompt_count_matches"] for row in turns)
    headroom_pass = all(row["context_has_1024_token_headroom"] for row in turns)
    receipt = {"context": context, "turns": turns, "tool_history_matches": tool_history_pass,
               "user_history_matches": user_history_pass, "prompt_counts_match": counts_pass,
               "context_headroom_pass": headroom_pass, "generation_token_ids_observed": False}
    receipt["prompt_audit_pass"] = tool_history_pass and user_history_pass and counts_pass and headroom_pass
    (args.run / "prompt_audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return 0 if receipt["prompt_audit_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
