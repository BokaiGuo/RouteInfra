#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Trace scheduler batch membership around the first known divergent token."""

import argparse
import json
from pathlib import Path

from run_sglang_event_and_dose import collect_a
from run_sglang_phase_interventions import audit_a
from run_sglang_priority_kv_mechanisms import LAUNCH, dump, run
from run_sglang_same_resume_match import A_FLAGS

def traced_worker(*args, **kwargs):
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process

    original = Scheduler.process_batch_result

    def witnessed(self, batch, result):
        members = [[req.origin_input_ids[0], len(req.origin_input_ids), len(req.output_ids)]
                   for req in batch.reqs if req.origin_input_ids]
        tracked = [(req, len(req.output_ids)) for req in batch.reqs
                   if req.origin_input_ids and req.origin_input_ids[0] == 57010
                   and 38 <= len(req.output_ids) <= 45]
        ret = original(self, batch, result)
        for req, before in tracked:
            if len(req.output_ids) == before + 1:
                print("DECODE_WITNESS " + json.dumps(dict(rid=req.rid, decode=batch.forward_mode.is_decode(),
                      members=members, count=len(req.output_ids), token=req.output_ids[-1])), flush=True)
        return ret

    Scheduler.process_batch_result = witnessed
    return run_scheduler_process(*args, **kwargs)


TRACE = f"""
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
from run_sglang_decode_witness import traced_worker
from sglang.srt.entrypoints import engine
engine.run_scheduler_process = traced_worker
"""


def audit_witness(log, requests):
    traces = [json.loads(line.split("DECODE_WITNESS ", 1)[1])
              for line in log.splitlines() if "DECODE_WITNESS " in line]
    events = [e for e in traces if e["count"] == 43 and e["decode"]
              and any(member == [57010, 192, 42] for member in e["members"])]
    expected = [r["background_ids"][1][42] for k, r in requests.items()
                if k.startswith("a-1808-0-") and r.get("valid")]
    return dict(token43_events=events, matches_stream_order=len(expected) == 4
                and [e["token"] for e in events] == expected, window=traces)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--port", type=int, default=18896)
    args = p.parse_args()
    args.model = args.model.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True)
    args.ready_timeout = 40
    for count in (52, 43):
        out = args.out_dir / f"tokens-{count}"
        rows, _ = run(args, out, 4096, dtype="bfloat16", profile_kv=False,
            launch=TRACE + LAUNCH, extra_args=(*A_FLAGS, "--decode-log-interval", "1"),
            kv_collect=lambda port, path: collect_a(port, path, lengths=(1664, 1808), trials=(0,),
                steps=26, fixed_tool=True, duplicate=True, long_count=count))
        dump(out / "audit.json", dict(pairs=audit_a(rows),
             batch_witness=audit_witness((out / "server.log").read_text(), rows)))


if __name__ == "__main__":
    main()
