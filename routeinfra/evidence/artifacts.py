# SPDX-License-Identifier: Apache-2.0
"""Model artifact integrity checks used as hard routing gates."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from routeinfra.contracts import FailureCode


def _digest_files(files: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ModelArtifactInspection:
    path: str
    complete: bool
    weight_digest: Optional[str]
    tokenizer_digest: Optional[str]
    weight_bytes: int
    architecture: Optional[str]
    missing_files: tuple[str, ...] = ()
    failure_code: Optional[FailureCode] = None
    detail: str = ""


def inspect_model_artifact(model_path: str | Path) -> ModelArtifactInspection:
    path = Path(model_path).expanduser().resolve(strict=False)
    if not path.is_dir():
        return ModelArtifactInspection(
            path=str(path),
            complete=False,
            weight_digest=None,
            tokenizer_digest=None,
            weight_bytes=0,
            architecture=None,
            missing_files=("model directory",),
            failure_code=FailureCode.MODEL_ARTIFACT_INCOMPLETE,
            detail="model path is not a directory",
        )

    config_path = path / "config.json"
    missing: list[str] = []
    architecture: Optional[str] = None
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            architectures = config.get("architectures") or []
            architecture = str(architectures[0]) if architectures else config.get("model_type")
        except (OSError, json.JSONDecodeError):
            missing.append("valid config.json")
    else:
        missing.append("config.json")

    index_paths = [path / "model.safetensors.index.json", path / "pytorch_model.bin.index.json"]
    index_path = next((item for item in index_paths if item.is_file()), None)
    weight_files: list[Path] = []
    if index_path is not None:
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            shard_names = sorted(set((index.get("weight_map") or {}).values()))
        except (OSError, json.JSONDecodeError):
            shard_names = []
            missing.append(f"valid {index_path.name}")
        for shard_name in shard_names:
            shard = path / str(shard_name)
            if shard.is_file() and shard.stat().st_size > 0:
                weight_files.append(shard)
            else:
                missing.append(str(shard_name))
        if not shard_names:
            missing.append("indexed weight shards")
    else:
        weight_files = [
            item
            for pattern in ("*.safetensors", "pytorch_model*.bin", "*.gguf")
            for item in path.glob(pattern)
            if item.is_file() and item.stat().st_size > 0
        ]
        if not weight_files:
            missing.append("model weights")

    tokenizer_candidates = [
        path / "tokenizer.json",
        path / "tokenizer.model",
        path / "vocab.json",
        path / "vocab.txt",
    ]
    tokenizer_files = [item for item in tokenizer_candidates if item.is_file()]
    if not tokenizer_files:
        missing.append("tokenizer artifact")

    complete = not missing
    return ModelArtifactInspection(
        path=str(path),
        complete=complete,
        weight_digest=_digest_files(weight_files) if weight_files else None,
        tokenizer_digest=_digest_files(tokenizer_files) if tokenizer_files else None,
        weight_bytes=sum(item.stat().st_size for item in weight_files),
        architecture=str(architecture) if architecture else None,
        missing_files=tuple(missing),
        failure_code=None if complete else FailureCode.MODEL_ARTIFACT_INCOMPLETE,
        detail="complete local model artifact" if complete else "missing: " + ", ".join(missing),
    )
