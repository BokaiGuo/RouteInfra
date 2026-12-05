import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_resident_probe import campaign, decide, saving, wall  # noqa: E402


def test_strict_break_even():
    assert not decide(100, 10, 0.001)["probe"]
    assert decide(100, 10, 0.001)["required_reuses"] == 101
    assert decide(101, 10, 0.001)["probe"]


@pytest.mark.parametrize("saving_us", [0, -1])
def test_no_gain_never_probes(saving_us):
    outcome = decide(1_000_000, saving_us, 0)
    assert not outcome["probe"]
    assert outcome["required_reuses"] is None


@pytest.mark.parametrize("inputs", [(True, 1, 0), (-1, 1, 0), (1, float("nan"), 0),
                                    (1, 1, -1), (1, 1, float("inf"))])
def test_invalid_inputs_fail_closed(inputs):
    with pytest.raises(ValueError):
        decide(*inputs)


def test_same_seed_yields_same_paired_schedule():
    a = campaign(lambda c, n: c[0] + 1, (1, 32), (3, 32), 101, 12, 42)
    b = campaign(lambda c, n: c[0] + 2, (1, 32), (3, 32), 101, 12, 42)
    schedule = lambda x: [(r["pair"], r["config"]) for r in x["samples"]]
    assert schedule(a) == schedule(b)
    assert all({schedule(a)[2*i][1], schedule(a)[2*i+1][1]} == {(1, 32), (3, 32)}
               for i in range(12))


def test_cost_scope_and_savings():
    row = {"spawn": {"wall_s": 3.2}, "resident": {"wall_s": 0.2, "cold_wall_s": 0.35}}
    assert [wall(row, mode) for mode in ("spawn", "resident", "resident_cold")] == [3.2, 0.2, 0.35]
    effect = {"parent_median_us": 20, "probe_median_us": 8, "lower95": 2}
    assert saving(effect, conservative=True) == 10
    assert saving(effect, conservative=False) == 12
