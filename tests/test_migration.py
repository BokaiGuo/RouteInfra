from __future__ import annotations

from routeinfra.migration import migrate_legacy_cli, migrate_legacy_config


def test_migrate_legacy_config_preserves_research_preset_semantics() -> None:
    manifest = migrate_legacy_config(
        {
            "inference": {
                "framework": "native_vllm",
                "model": "/models/qwen",
                "batch_size": 4,
            },
            "runtime": {"remote_kv_endpoint": "mock://kv"},
        },
        source="legacy.yaml",
    )

    assert manifest["apiVersion"] == "routeinfra.io/v1alpha1"
    assert manifest["kind"] == "RouteExperiment"
    assert manifest["spec"]["inference"]["engine"] == "fusion_infer"
    assert manifest["spec"]["inference"]["profile"] == "native_vllm"
    assert manifest["spec"]["model"]["ref"] == "/models/qwen"
    assert manifest["metadata"]["annotations"]["routeinfra.io/migrated-from"] == "legacy.yaml"


def test_migrate_legacy_cli_maps_names_without_executing_command() -> None:
    manifest = migrate_legacy_cli(
        [
            "aif-infer",
            "--framework",
            "sglang",
            "--model",
            "/models/qwen",
            "--dataset",
            "data/test.json",
            "--batch-size",
            "2",
        ]
    )

    assert manifest["spec"]["inference"]["engine"] == "fusion_infer"
    assert manifest["spec"]["inference"]["profile"] == "sglang"
    assert manifest["spec"]["workload"]["dataset"] == "data/test.json"
    assert manifest["spec"]["workload"]["batch_size"] == 2
