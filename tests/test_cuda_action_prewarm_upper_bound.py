from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cuda_action_prewarm_upper_bound as experiment


def row(family, savings, capture):
    return {
        "family": family,
        "capture_total_s": capture * 4,
        "per_shape": {
            "shape": {
                "paired_savings_s": savings,
                "capture_s": capture,
            }
        },
    }


def test_prewarm_break_even_requires_positive_replay_savings():
    result = experiment.summarize([
        row(family, 0.001, 0.005) for family in experiment.FAMILIES
    ])
    assert result["advance"]
    assert all(
        result["cells"][str(family)]["all_shapes_resident"][
            "estimated_break_even_reuses"
        ] == 20
        for family in experiment.FAMILIES
    )


def test_prewarm_rejects_nonpositive_or_unamortizable_replay():
    no_savings = experiment.summarize([
        row(family, -0.0001, 0.05) for family in experiment.FAMILIES
    ])
    too_costly = experiment.summarize([
        row(family, 0.0001, 0.05) for family in experiment.FAMILIES
    ])
    assert not no_savings["advance"]
    assert no_savings["cells"]["1"]["all_shapes_resident"][
        "estimated_break_even_reuses"
    ] is None
    assert not too_costly["advance"]
    assert too_costly["cells"]["1"]["all_shapes_resident"][
        "estimated_break_even_reuses"
    ] == 2000
