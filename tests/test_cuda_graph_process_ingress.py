from io import BytesIO
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_graph_process_ingress as ingress


def test_receive_requires_full_timestamp():
    assert ingress.receive(BytesIO(ingress.STAMP.pack(17))) == 17
    with pytest.raises(RuntimeError, match="missing ingress"):
        ingress.receive(BytesIO(b"\0"))


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="Linux affinity required")
def test_process_queue_preserves_order_and_latency_accounting():
    seen = []

    def execute(slot, shape):
        seen.append((slot, shape))
        return "eager", slot % 2

    rows = ingress.process_paced((128, 256, 128), execute,
                                 cpu=min(os.sched_getaffinity(0)))
    assert seen == [(0, 128), (1, 256), (2, 128)]
    for row in rows:
        assert all(value >= 0 for value in row[2:6])
        assert sum(row[2:5]) == pytest.approx(row[5], abs=1e-12)
