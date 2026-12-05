from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cuda_feedback_decision import (  # noqa: E402
    ARMS, CAP, CONFIGS, KEYS, LOCAL_CONTROL, PARENT, PROBE, _config_name,
    analyze, feedback_cards, read_call, token_spread,
)


def test_feedback_arms_share_reference_bound_facts():
    samples = {_config_name(c): [t] for c, t in zip(
        (PARENT, LOCAL_CONTROL, PROBE), (6.0, 13.0, 8.0), strict=True,
    )}
    cards, truth = feedback_cards(samples, {"sample_ncu": {}})
    assert truth == {"probe_vs_parent": "slower", "probe_vs_local": "faster"}
    assert "computed_probe_comparisons" not in cards["no_feedback_retry"]
    assert all(cards[arm]["computed_probe_comparisons"] == truth for arm in ARMS[1:])
    assert "ncu_at_search_size" not in cards["timing"]
    assert cards["raw_ncu"]["ncu_at_search_size"] == cards["diagnosis"]["ncu_at_search_size"]


def test_readback_errors_do_not_discard_a_valid_choice():
    truth = dict.fromkeys(KEYS, "unknown")
    call = {"done_reason": "stop", "output_tokens": CAP,
            "response": {"choice": "A", "probe_vs_local": "unknown"}}
    valid = read_call(call, {"A": "mapping"}, truth)
    assert valid["mapping"] == "mapping"
    assert valid["readback"] == {"probe_vs_parent": False, "probe_vs_local": True}
    assert read_call({**call, "done_reason": "length"}, {"A": "mapping"}, truth)["mapping"] is None


def test_scoring_separates_recovery_from_beating_parent():
    sizes = (71, 91)
    parent, probe, faster = map(_config_name, (PARENT, PROBE, (1, 256)))
    timings = {probe: 10.0, parent: 8.0, faster: 7.5}
    surface = {"pairs": 2, "rows": [
        {"n": n, "pair_id": i, "config": name, "time_us": timings.get(name, 12.0),
         "correctness": "pass"}
        for n in sizes for i in range(2) for name in map(_config_name, CONFIGS)
    ]}
    choices = dict(zip(ARMS, (probe, parent, faster, None), strict=True))
    calls = {arm: {
        "input_tokens": 200 + i,
        "scored": {"mapping": choice, "readback": dict.fromkeys(KEYS, False)},
    } for i, (arm, choice) in enumerate(choices.items())}
    blocks = [{"block": 0, "precommit": {"scored": {"mapping": probe}}, "arms": calls}]
    results = analyze(blocks, surface, sizes, 5)
    assert token_spread(calls) == 3
    assert results["token_match_passed"]
    assert results["arms"]["timing"]["pfg"] == results["arms"]["retain_parent"]["pfg"] == 1
    assert results["arms"]["timing"]["beats_parent"] == 0
    assert results["arms"]["raw_ncu"]["beats_parent"] == 1
    assert results["arms"]["diagnosis"]["scheduled"] == 1
    assert results["arms"]["diagnosis"]["valid"] == results["arms"]["diagnosis"]["pfg"] == 0
    calls["no_feedback_retry"]["input_tokens"] = None
    assert not analyze(blocks, surface, sizes, 5)["token_match_passed"]
    surface["rows"][0]["correctness"] = "fail"
    with pytest.raises(ValueError, match="invalid holdout"):
        analyze(blocks, surface, sizes, 5)
