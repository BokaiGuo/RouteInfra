# SPDX-License-Identifier: Apache-2.0
"""Migration helpers for legacy AI Framework configs and command lines."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from routeinfra.core.presets import LEGACY_FRAMEWORK_TO_PRESET


def _sections(document: Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(document.get("defaults"), Mapping):
        return dict(document["defaults"])
    return {
        key: dict(value)
        for key, value in document.items()
        if isinstance(value, Mapping) and key not in {"profiles", "metadata"}
    }


def migrate_legacy_config(
    document: Mapping[str, Any],
    *,
    source: str = "legacy-config",
) -> dict[str, Any]:
    sections = _sections(document)
    inference = dict(sections.get("inference") or {})
    request = dict(sections.get("request") or {})
    runtime = dict(sections.get("runtime") or {})
    parallel = dict(sections.get("parallel") or {})
    optimization = dict(sections.get("optimization") or {})
    extra = dict(sections.get("extra") or {})

    model_ref = inference.pop("model_path", None) or inference.pop("model", None)
    tokenizer_ref = inference.pop("tokenizer_path", None) or inference.pop("tokenizer", None)
    dataset = request.pop("dataset_path", None) or inference.pop("dataset", None)
    selected = str(inference.pop("framework", "fusion_infer"))
    explicit_profile = inference.pop("preset", None)
    legacy_profile = LEGACY_FRAMEWORK_TO_PRESET.get(selected)
    engine = "fusion_infer" if legacy_profile else selected
    profile = explicit_profile or legacy_profile or ("research" if engine == "fusion_infer" else None)

    workload: dict[str, Any] = dict(request)
    if dataset is not None:
        workload["dataset"] = dataset
    if "batch_size" in inference:
        workload["batch_size"] = inference.pop("batch_size")
    for old_name, new_name in (("max_new_tokens", "output_tokens"),):
        if old_name in inference:
            workload[new_name] = inference.pop(old_name)

    return {
        "apiVersion": "routeinfra.io/v1alpha1",
        "kind": "RouteExperiment",
        "metadata": {
            "name": Path(source).stem.replace("_", "-") or "migrated-experiment",
            "annotations": {
                "routeinfra.io/migrated-from": source,
                "routeinfra.io/legacy-schema": str(document.get("schema_version") or "unversioned"),
            },
        },
        "spec": {
            "model": {"ref": model_ref, "tokenizer_ref": tokenizer_ref},
            "inference": {
                "engine": engine,
                "profile": profile,
                **inference,
            },
            "workload": workload,
            "parallel": parallel,
            "optimization": optimization,
            "kv": runtime,
            "extra": extra,
        },
    }


def migrate_legacy_cli(argv: Sequence[str]) -> dict[str, Any]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("command", nargs="?", default="aif-infer")
    parser.add_argument("--framework", default="fusion_infer")
    parser.add_argument("--preset")
    parser.add_argument("--model", "--model-path", dest="model_path")
    parser.add_argument("--tokenizer", "--tokenizer-path", dest="tokenizer_path")
    parser.add_argument("--dataset", dest="dataset_path")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--remote-kv-endpoint")
    args, unknown = parser.parse_known_args(list(argv))
    document = {
        "inference": {
            "framework": args.framework,
            "preset": args.preset,
            "model_path": args.model_path,
            "tokenizer_path": args.tokenizer_path,
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
        },
        "request": {"dataset_path": args.dataset_path},
        "runtime": {"remote_kv_endpoint": args.remote_kv_endpoint},
        "extra": {"unparsed_legacy_args": unknown},
    }
    return migrate_legacy_config(document, source="legacy-cli")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Migrate an AI Framework YAML config to RouteInfra")
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    document = yaml.safe_load(args.input.read_text(encoding="utf-8")) or {}
    manifest = migrate_legacy_config(document, source=str(args.input))
    rendered = yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True)
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.write_text(rendered, encoding="utf-8")
