#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Record and replay a two-generation token DAG on local SGLang."""

import argparse
import asyncio
from dataclasses import asdict
from pathlib import Path

from routeinfra.research.token_serving_replay import (
    SGLangTokenEndpoint, TokenStage, replay_tokens, token_digest,
)
from run_sglang_cutover_cost import dump, server


async def smoke(port):
    endpoint = SGLangTokenEndpoint(f"http://127.0.0.1:{port}")
    ids = (32000,) * 112 + (32001,) * 16
    first = await endpoint.generate(ids, 4)
    resume = ids + first.output_ids + (33, 34)
    second = await endpoint.generate(resume, 4)
    trace = (TokenStage("phase1", input_ids=ids, output_ids=first.output_ids),
             TokenStage("tool", ("phase1",), tool_wait_s=.02, tool_kind="lookup", declared_result_size="short"),
             TokenStage("resume", ("tool",), input_ids=resume, output_ids=second.output_ids))
    events = await replay_tokens(trace, endpoint.generate)
    return {"events": [asdict(e) for e in events],
            "recorded_output_digests": [token_digest(first.output_ids), token_digest(second.output_ids)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18823)
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir.mkdir(parents=True)
    with server(args, args.out_dir / "engine", 4096):
        receipt = asyncio.run(smoke(args.port))
    dump(args.out_dir / "receipt.json", receipt)
    if any(e["error"] for e in receipt["events"]):
        raise SystemExit("Token DAG attestation failed; see receipt")
    print("Two GPU generations passed exact token replay with the recorded tool dependency.")


if __name__ == "__main__":
    main()
