from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_sglang_resume_admission_boundary import metrics, summarize


def test_boundary_is_verified_from_stream_activity_not_arm_label():
    def row(sent, first, last):
        return {"submitted_ns": sent * 10**6, "first_ns": first * 10**6,
                "last_ns": last * 10**6, "completed_ns": (last + 1) * 10**6,
                "ttft_ms": first - sent}

    common = {"long": row(0, 10, 2000), "target": row(20, 49, 49),
              "resume": row(1002, 1450, 1500)}
    claimed = common | {"gate": row(70, 85, 600), "contender": row(820, 850, 1400)}
    waiting = common | {"gate": row(700, 710, 1210), "contender": row(820, 1505, 1900)}
    assert metrics(claimed, "claimed")["valid"]
    assert metrics(waiting, "waiting")["valid"]
    assert not metrics(claimed, "waiting")["valid"]
    assert not metrics(waiting, "claimed")["valid"]
    assert metrics(claimed, "claimed")["release_to_first_ms"] == 450


def test_invalid_cells_still_count_in_total_and_slo():
    invalid = {"valid": False, "slo": True}
    result = summarize([{"metrics": {p: {0: invalid, 10: invalid} for p in ("claimed", "waiting")},
                         "mismatch_roles": []}])
    assert result["waiting"]["total_pairs"] == 1
    assert result["waiting"]["valid_pairs"] == 0
    assert result["waiting"]["all_slo_passes"] == 2
    assert result["waiting"]["valid_pair_median_savings_ms"]["path_ms"] is None
