import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "run_cuda_operator_factor_choice_replay.py"
SPEC = importlib.util.spec_from_file_location("factor_choice_replay", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _row(size, seed, mode, flash, cudnn, *, held=False):
    stage = "held" if held else "short"
    return {
        "size": size,
        "seed": seed,
        "mode": mode,
        "short": {
            "wall_s": 0.1,
            "samples": [
                {"config": ["flash"], "correct": True, "us": flash},
                {"config": ["cudnn"], "correct": True, "us": cudnn},
            ],
        },
        "full": {
            "wall_s": 0.2,
            "samples": [
                {"config": ["flash"], "correct": True, "us": flash},
                {"config": ["cudnn"], "correct": True, "us": cudnn},
            ],
        },
        "held": {
            "wall_s": 0.2,
            "samples": [
                {"config": ["flash"], "correct": True, "us": flash},
                {"config": ["cudnn"], "correct": True, "us": cudnn},
            ],
        },
        "capture_s": {"flash": 0.03, "cudnn": 0.04} if mode == "graph" else {},
    }


def test_each_factor_has_multiple_probe_choices():
    assert all(len(probes) >= 2 for probes in MODULE.FACTORS.values())


def test_factor_first_and_flat_schemas_encode_opposite_choice_order():
    hierarchical = MODULE._output_schema("factor_first")["oneOf"][0]["properties"]
    flat = MODULE._output_schema("flat")["oneOf"][0]["properties"]
    assert list(hierarchical) == ["factor_id", "probe_action_id", "decision"]
    assert list(flat) == ["probe_action_id", "factor_id", "decision"]


def test_decision_parser_enforces_factor_action_binding():
    good = MODULE._parse_decision({
        "response": '{"factor_id":"operator_variant",'
        '"probe_action_id":"operator_graph","decision":"probe"}'
    })
    bad = MODULE._parse_decision({
        "response": '{"factor_id":"invocation_policy",'
        '"probe_action_id":"operator_graph","decision":"probe"}'
    })
    assert good["valid"] and good["action_id"] == "operator_graph"
    assert not bad["valid"] and bad["action_id"] == "stop"


def test_probe_updates_only_its_cells_before_deterministic_deployment():
    calibration_rows = [
        _row(100, 1, "eager", 10.0, 11.0),
        _row(100, 1, "graph", 8.0, 7.0),
    ]
    calibration = MODULE._calibration_profiles(calibration_rows)
    search_rows = [
        _row(100, 2, "eager", 12.0, 6.0),
        _row(100, 2, "graph", 8.0, 7.0),
    ]
    holdout_rows = [
        _row(100, 2, "eager", 10.0, 9.0, held=True),
        _row(100, 2, "graph", 8.0, 7.0, held=True),
    ]
    result = MODULE._evaluate_decision(
        "operator_eager",
        queue=(100,),
        seed=2,
        calibration_profiles=calibration,
        search_rows=search_rows,
        holdout_rows=holdout_rows,
        reuse=1_000_000,
    )
    assert result["deployment_by_size"]["100"] == ["eager", "cudnn"]
    assert result["gross_vs_eager_flash_s"] == 1.0
    assert result["probe_s"] == 0.1
    assert result["confirmation_s"] == 0.2
    assert result["capture_s"] == 0.0
    assert abs(result["net_s"] - 0.7) < 1e-12
    assert result["correct"]


def test_graph_probe_charges_only_its_capture_work():
    calibration = MODULE._calibration_profiles([
        _row(100, 1, "eager", 10.0, 11.0),
        _row(100, 1, "graph", 8.0, 7.0),
    ])
    search_rows = [
        _row(100, 2, "eager", 10.0, 11.0),
        _row(100, 2, "graph", 8.0, 7.0),
    ]
    holdout_rows = [
        _row(100, 2, "eager", 10.0, 11.0, held=True),
        _row(100, 2, "graph", 8.0, 7.0, held=True),
    ]
    result = MODULE._evaluate_decision(
        "operator_graph",
        queue=(100,),
        seed=2,
        calibration_profiles=calibration,
        search_rows=search_rows,
        holdout_rows=holdout_rows,
        reuse=1_000_000,
    )
    assert result["capture_s"] == 0.07
