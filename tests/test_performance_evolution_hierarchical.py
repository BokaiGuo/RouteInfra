# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import replace

import pytest

from routeinfra.research.performance_evolution.hierarchical import (
    AdversarialInput,
    MacroTransition,
    append_hardening_case,
    hindsight_potential_examples,
    potential_shaping_reward,
    synthesize_adversarial_integer,
)
from scripts.run_cuda_redteam_control import _parse_ncu_csv


def transition(
    step: int,
    *,
    run: str = "run-a",
    lineage: str = "lineage-a",
    verified: bool = True,
    speedup: float | None = 1.0,
) -> MacroTransition:
    return MacroTransition(
        task_family="affine",
        lineage_id=lineage,
        run_id=run,
        step=step,
        state=(float(step), 0.25),
        action=f"action-{step}",
        verified=verified,
        terminal_speedup=speedup if verified else None,
        receipt_id=f"receipt-{run}-{step}",
    )


def test_hindsight_labels_reward_slow_preparatory_steps_from_future_best():
    rows = hindsight_potential_examples(
        (
            transition(0, speedup=0.92),
            transition(1, verified=False, speedup=None),
            transition(2, speedup=1.7),
            transition(3, speedup=1.2),
        )
    )

    assert [row.target_log_speedup for row in rows] == pytest.approx(
        [math.log(1.7), math.log(1.7), math.log(1.7), math.log(1.2)]
    )


def test_hindsight_does_not_leak_future_reward_between_runs():
    rows = hindsight_potential_examples(
        (
            transition(0, run="fast", lineage="fast-lineage", speedup=2.0),
            transition(0, run="slow", lineage="slow-lineage", speedup=1.1),
        )
    )

    assert [row.target_log_speedup for row in rows] == pytest.approx(
        [math.log(2.0), math.log(1.1)]
    )


def test_adversarial_integer_synthesizes_non_multiple_shape():
    z3_python = os.environ.get("ROUTEINFRA_Z3_PYTHON", sys.executable)
    available = subprocess.run(
        [z3_python, "-c", "import z3"],
        check=False,
        capture_output=True,
        text=True,
    )
    if available.returncode:
        pytest.skip("no configured Python environment with z3-solver")
    case = synthesize_adversarial_integer(
        assumption="multiple_of_width",
        vector_width=8,
        minimum=16,
        maximum=256,
        python_executable=z3_python,
    )

    assert case.value == 17
    assert case.value % case.vector_width != 0
    assert case.solver.startswith("z3-")


def test_hardening_corpus_is_idempotent(tmp_path):
    case = AdversarialInput(
        value=17,
        assumption="multiple_of_width",
        vector_width=8,
        solver="z3-test",
        constraint_digest="sha256:constraint",
    )
    path = tmp_path / "cases.jsonl"

    first = append_hardening_case(
        path,
        case,
        candidate_digest="sha256:candidate",
        outcome="counterexample",
        receipt_id="receipt-1",
    )
    second = append_hardening_case(
        path,
        case,
        candidate_digest="sha256:candidate",
        outcome="counterexample",
        receipt_id="receipt-1",
    )

    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert first == second
    assert len(records) == 1
    assert records[0]["value"] == 17


def test_potential_shaping_reward_is_discounted_difference():
    assert potential_shaping_reward(0.2, 0.8, discount=0.9) == pytest.approx(0.52)


def test_macro_transition_fails_closed_on_unverified_speedup():
    with pytest.raises(ValueError, match="must not carry"):
        replace(transition(0), verified=False, terminal_speedup=1.2)


def test_ncu_csv_parser_extracts_numeric_metrics():
    text = (
        '==PROF== Connected\n'
        '"ID","Section Name","Metric Name","Metric Unit","Metric Value"\n'
        '"0","GPU Speed Of Light Throughput","Duration","ns","1234"\n'
        '"0","Occupancy","Achieved Occupancy","%","82.5"\n'
    )

    metrics = _parse_ncu_csv(text)

    assert metrics["Duration"] == {
        "section": "GPU Speed Of Light Throughput",
        "value": "1234",
        "unit": "ns",
    }
    assert metrics["Achieved Occupancy"]["value"] == "82.5"
