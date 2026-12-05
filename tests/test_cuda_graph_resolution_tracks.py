from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_graph_resolution_tracks as experiment


def test_same_marginals_and_expected_replay_horizon():
    for track, cfg in experiment.TRACKS.items():
        for index, (a, b, count, *_) in enumerate(cfg["families"]):
            for values, hits in experiment.workloads(track, index).values():
                assert Counter(values) == {a: count, b: count}
                lease = experiment.paced.Lease(a)
                paths = Counter(lease.step(i, shape) for i, shape in enumerate(values))
                assert paths[True, False] == hits
                assert paths[False, True] == 1


def test_sham_thresholds_are_not_interchangeable():
    blocks = {"blocks": [{"pattern": p, "gates_pass": True, "net_s": .012}
                         for p in ("short", "long")]}
    assert not experiment.sham_gate(blocks, experiment.TRACKS["fine"]["sham"])
    assert experiment.sham_gate(blocks, experiment.TRACKS["robust"]["sham"])
    assert not experiment.sham_gate({"blocks": blocks["blocks"][:1]}, .015)


def test_both_directions_must_confirm_the_effect():
    blocks = {"blocks": [{"pattern": "short", "orientation": o, "gates_pass": True,
                         "net_s": -.022} for o in ("ABBA", "BAAB")]}
    assert experiment.label(blocks, "short", .020) == "eager"
    blocks["blocks"][1]["net_s"] = -.019
    assert experiment.label(blocks, "short", .020) == "undetermined"
