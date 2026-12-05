import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_veto_switch import action, gates, update  # noqa: E402


def test_support_boundary_opens_veto_without_rank_upside():
    lead = {"gross": 10, "gross_low": 9, "cost": 4, "cost_high": 5, "short_max": 1}
    rival = {"gross_high": 2, "cost_low": 3, "short_max": 2}
    assert gates(lead, rival, False) == {"veto": -1, "switch": -2}
    margins = gates(lead, rival, True)
    assert margins == {"veto": 4, "switch": -2}
    assert action("split", "a", margins) == "veto"
    assert action("always_veto", None, margins) is None
    assert action("split", "a", {"veto": 0, "switch": 0}) is None


def receipt(*effects):
    return {"effects": {c: {"parent_median_us": 100, "probe_median_us": 100-saving, "lower95": lower}
                        for c, saving, lower in effects},
            "samples": [{"config": c, "host_s": 0.002}
                        for c in ("p", *(e[0] for e in effects), "p", *(e[0] for e in effects))]}


def test_evidence_updates_only_the_intended_action():
    top = ("a", "b")
    assert update("veto", "p", top, 1000, receipt(("a", 0, 1))) is None
    assert update("switch", "p", top, 1000, receipt(("a", 0, 1), ("b", 0, 1))) == "a"
    assert update("switch", "p", top, 1000, receipt(("a", 60, 1.5), ("b", 80, 1.5))) == "b"
