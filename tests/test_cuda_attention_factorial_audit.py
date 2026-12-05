import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_cuda_attention_factorial import audit  # noqa: E402
from run_cuda_attention_mode_ranking import C, F, QUEUES  # noqa: E402


def receipt(cudnn, flash):
    return {"samples": [
        {"pair": i, "config": [C], "us": cudnn, "correct": True}
        for i in range(3)
    ] + [
        {"pair": i, "config": [F], "us": flash, "correct": True}
        for i in range(3)
    ]}


def test_queue_cluster_audit_reads_matched_mode_cells(tmp_path):
    (tmp_path / "protocol.json").write_text(json.dumps({"queues": QUEUES}))
    rows = []
    for queue in QUEUES:
        for size in queue:
            for seed in (1, 2):
                rows.extend((
                    {"size": size, "seed": seed, "mode": "eager",
                     "held": receipt(12, 10)},
                    {"size": size, "seed": seed, "mode": "graph",
                     "held": receipt(8, 10)},
                ))
    (tmp_path / "holdout.json").write_text(json.dumps({"rows": rows}))
    result = audit(tmp_path)
    assert result["queues"] == 6
    assert result["mean_interaction_us"] == 4
    assert result["descriptive_queue_bootstrap95_us"] == [4, 4]


def test_queue_cluster_audit_fails_closed_on_missing_mode(tmp_path):
    (tmp_path / "protocol.json").write_text(json.dumps({"queues": QUEUES}))
    (tmp_path / "holdout.json").write_text(json.dumps({"rows": [
        {"size": QUEUES[0][0], "seed": 1, "mode": "eager", "held": receipt(12, 10)}
    ]}))
    try:
        audit(tmp_path)
    except ValueError as exc:
        assert "incomplete invocation-policy cells" in str(exc)
    else:
        raise AssertionError("incomplete matched block must be rejected")
