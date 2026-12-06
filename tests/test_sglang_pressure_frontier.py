from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sglang_decode_witness import audit_witness
from run_sglang_pressure_frontier import LENGTHS, OFFSETS, audit


def test_pressure_audit_requires_an_actual_overlap_and_uses_the_deadline():
    def req(start, end):
        return dict(submitted_ns=start, first_ns=end-1, completed_ns=end, output_digest="x")

    rows = {}
    for length in LENGTHS:
        for trial in range(2):
            for offset in OFFSETS:
                pressure = req(200_000_000 + offset * 1_000_000, 285_000_000 + offset * 1_000_000)
                resume = req(200_000_000, 220_000_000 + (20_000_000 if offset == -40 else 0))
                rounds = [dict(due_ns=200_000_000, prime=req(0, 1), first=req(1, 2),
                               pressure=pressure, resume=resume)]
                rows[f"{length}/{trial}/{offset}"] = dict(rounds=rounds, workflow_ms=300)
    assert all(r["parity"] for r in audit(rows))
    for r in audit(rows):
        assert r["overlap_at_resume"] == (r["offset_ms"] == -40)
        assert r["resume_delta_ms"] == (20 if r["offset_ms"] == -40 else 0)


def test_decode_witness_matches_only_token_43_of_the_intended_request():
    events, requests = [], {}
    for i in range(4):
        events.append("DECODE_WITNESS " + json.dumps(dict(
            count=43, decode=True, members=[[57010, 192, 42]], token=i)))
        requests[f"a-1808-0-{i}"] = dict(valid=True, background_ids=[[], [0]*42 + [i]])
    assert audit_witness("\n".join(events), requests)["matches_stream_order"]
    assert not audit_witness("\n".join(events[::-1]), requests)["matches_stream_order"]
