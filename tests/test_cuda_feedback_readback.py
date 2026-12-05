from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_feedback_readback import ARMS, evidence, fixtures, score, summarize  # noqa: E402


def test_direction_controls_reverse_both_references():
    rows = fixtures(6.6082, 13.2143, 7.9564)
    assert len(rows) == 12
    assert rows[0]["expected"] == {"probe_vs_parent": "slower", "probe_vs_local": "faster"}
    for base, reverse in zip(rows[::2], rows[1::2], strict=True):
        assert base["latency_us"]["probe"] == reverse["latency_us"]["probe"]
        assert all(reverse["expected"][k] != v for k, v in base["expected"].items())
    explicit = evidence(rows[0], "explicit_latency_ratio")
    assert explicit["probe_latency_divided_by_parent_latency"] > 1
    assert explicit["probe_latency_divided_by_local_latency"] < 1


def test_incomplete_and_wrong_reference_are_not_successes():
    expected = fixtures(6.6082, 13.2143, 7.9564)[0]["expected"]
    assert not score(expected, expected, complete=False)["both_correct"]
    result = score(dict.fromkeys(expected, "faster"), expected, complete=True)
    assert result["valid"] and result["probe_vs_local"] and not result["both_correct"]
    assert not score({"probe_vs_parent": "slower"}, expected, complete=True)["valid"]


def test_computed_relations_stay_reference_bound_on_fresh_controls():
    fixed = fixtures(6.6082, 13.2143, 7.9564)
    fresh = fixtures(6.6082, 13.2143, 7.9564, synthetic_seed=19)
    assert fresh[:2] == fixed[:2]
    assert fresh[2:] != fixed[2:]
    for row in fresh:
        plain = evidence(row, "explicit_latency_ratio")
        card = evidence(row, "computed_relations")
        assert card.pop("measured_latency_comparisons") == [
            {"reference": ref, "probe_is": row["expected"][f"probe_vs_{ref}"]}
            for ref in ("parent", "local")
        ]
        assert card == plain


def test_gate_requires_measured_case_even_with_eleven_correct():
    rows = [
        {"arm": arm, "fixture": case, "call": {},
         "score": score(case["expected"], case["expected"], complete=True)}
        for case in fixtures(6.6082, 13.2143, 7.9564) for arm in ARMS
    ]
    assert summarize(rows)["readback_gate_passed"]
    measured = rows[1]
    measured["score"] = score({}, measured["fixture"]["expected"], complete=False)
    result = summarize(rows)
    assert result["explicit_latency_ratio"]["both_correct"] == 11
    assert not result["readback_gate_passed"]
