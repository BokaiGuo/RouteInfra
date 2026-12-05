# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_cuda_feedback_presentation import (
    CONFIGS,
    LOCAL_CONTROL,
    PARENT,
    PROBE,
    _choose_hidden_sizes,
    _parse_model_json,
    _training_observation,
    _valid_decision,
    load_evidence,
)


def test_training_feedback_arms_are_nested_information_conditions() -> None:
    root = Path("benchmark_results/cuda-mapping-factorial-final-20261203")
    samples, profiles = load_evidence(root)
    timing = _training_observation("timing_only", samples, profiles)
    raw = _training_observation("raw_ncu", samples, profiles)
    structured = _training_observation("structured_diagnosis", samples, profiles)

    assert timing["timing"] == raw["timing"] == structured["timing"]
    assert "raw_ncu" not in timing
    assert raw["raw_ncu"] == structured["raw_ncu"]
    assert "diagnostic_card" not in raw
    assert "do not identify cause" in structured["diagnostic_card"]
    assert "decision parent" in structured["diagnostic_card"]
    assert set(profiles) == {
        f"items{PARENT[0]}_threads{PARENT[1]}",
        f"items{LOCAL_CONTROL[0]}_threads{LOCAL_CONTROL[1]}",
        f"items{PROBE[0]}_threads{PROBE[1]}",
    }


def test_menu_and_response_validator_fail_closed() -> None:
    valid = {
        "selected_items_per_thread": 2,
        "selected_threads_per_block": 64,
        "predicted_holdout_effect": "faster",
        "confidence": 70,
        "rationale": "conditional mapping effect",
        "falsification_probe": "compare at another block size",
    }
    assert _valid_decision(valid)
    assert not _valid_decision({**valid, "selected_threads_per_block": 32})
    assert not _valid_decision({**valid, "confidence": 101})
    assert not _valid_decision(valid, postfeedback=True)
    postfeedback = {
        **valid,
        "evidence_citation": "probe was faster locally",
        "action_changed": False,
    }
    assert _valid_decision(postfeedback, postfeedback=True)
    assert not _valid_decision(
        {**postfeedback, "action_changed": "false"}, postfeedback=True
    )
    assert _parse_model_json(json.dumps(valid)) == valid


def test_hidden_holdout_sizes_are_reproducible_and_unseen() -> None:
    used = {1_048_576, 1_048_579, 524_287}
    first = _choose_hidden_sizes(123, set(used))
    second = _choose_hidden_sizes(123, set(used))
    assert first == second
    assert len(set(first)) == 2
    assert not (set(first) & used)
    assert all(n % 2 == 1 for n in first)
    assert all(config in CONFIGS for config in (PARENT, PROBE))
