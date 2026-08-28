# SPDX-License-Identifier: Apache-2.0
"""
数据与请求构造模块（P2 阶段骨架）。

目标：
- 统一数据集加载、合成请求、tokenizer 相关的公共逻辑
- 供推理/并行/优化/测试等场景复用
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Union


@dataclass
class InferenceRequest:
    prompt: str
    input_len: int
    output_len: int
    metadata: dict[str, Any] | None = None
    request_id: str | None = None
    priority: int = 0
    timeout_s: float | None = None


def _numeric_stats(values: Sequence[int]) -> dict[str, Any]:
    normalized = [int(value) for value in values]
    if not normalized:
        return {
            "count": 0,
            "min": 0,
            "max": 0,
            "avg": 0.0,
            "total": 0,
        }
    total = sum(normalized)
    return {
        "count": len(normalized),
        "min": min(normalized),
        "max": max(normalized),
        "avg": round(total / len(normalized), 3),
        "total": total,
    }


def _path_digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]


def describe_dataset_identity(
    dataset_path: Optional[Union[str, Path]],
) -> dict[str, Any] | None:
    if not dataset_path:
        return None
    raw_path = Path(dataset_path).expanduser()
    exists = raw_path.exists()
    resolved_path = raw_path.resolve(strict=False)
    identity = {
        "path": str(resolved_path),
        "exists": exists,
        "path_kind": (
            "file" if raw_path.is_file() else "directory" if raw_path.is_dir() else "missing"
        ),
        "path_digest": hashlib.sha256(str(resolved_path).encode("utf-8")).hexdigest()[:16],
    }
    if exists:
        stat = raw_path.stat()
        identity["size_bytes"] = int(stat.st_size)
        identity["mtime_ns"] = int(stat.st_mtime_ns)
        if raw_path.is_file():
            identity["content_digest"] = _path_digest(raw_path)
    return identity


def summarize_inference_requests(
    requests: Sequence[InferenceRequest],
    *,
    dataset_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    source_breakdown: Counter[str] = Counter()
    profiles: set[str] = set()
    scopes: set[str] = set()

    for req in requests:
        metadata = dict(req.metadata or {})
        nested_metadata = metadata.get("metadata")
        nested = nested_metadata if isinstance(nested_metadata, dict) else {}
        source = (
            metadata.get("source")
            or nested.get("source")
            or ("dataset" if dataset_path else "synthetic")
        )
        source_breakdown[str(source)] += 1
        profile = metadata.get("profile") or nested.get("profile")
        if profile:
            profiles.add(str(profile))
        scope = metadata.get("scope") or nested.get("scope")
        if scope:
            scopes.add(str(scope))

    return {
        "request_count": len(requests),
        "dataset_identity": describe_dataset_identity(dataset_path),
        "declared_input_token_stats": _numeric_stats([req.input_len for req in requests]),
        "declared_output_token_stats": _numeric_stats([req.output_len for req in requests]),
        "prompt_char_stats": _numeric_stats([len(req.prompt) for req in requests]),
        "source_breakdown": dict(sorted(source_breakdown.items())),
        "profiles": sorted(profiles),
        "scope_count": len(scopes),
        "scope_sample": sorted(scopes)[:5],
    }


def load_requests_from_file(
    path: Union[str, Path],
    num_samples: Optional[int] = None,
) -> List[InferenceRequest]:
    """从 JSON/JSONL/纯文本读取请求列表。"""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"数据集文件不存在: {file_path}")

    ext = file_path.suffix.lower()
    if ext in {".json", ".jsonl", ".ndjson"}:
        requests = _load_from_json_like(file_path, ext == ".json")
    else:
        # 回退为逐行纯文本
        with file_path.open("r", encoding="utf-8") as fh:
            lines = [line.strip() for line in fh if line.strip()]
        requests = [
            InferenceRequest(prompt=line, input_len=len(
                line.split()), output_len=32)
            for line in lines
        ]

    if num_samples is not None:
        requests = requests[: num_samples]

    return _ensure_request_ids(requests, prefix=file_path.stem or "dataset")


def build_synthetic_requests(
    num_samples: int,
    input_len: int,
    output_len: int,
    prompt_template: str | None = None,
    seed: int = 0,
) -> List[InferenceRequest]:
    """生成合成请求。"""
    if num_samples <= 0:
        return []

    template = (prompt_template or "Hello world").strip() or "Hello"
    random.seed(seed)
    requests: List[InferenceRequest] = []
    vocabulary = template.split()

    for idx in range(num_samples):
        words = random.choices(vocabulary, k=max(input_len, 1))
        prompt = " ".join(words)
        metadata = {"source": "synthetic", "index": idx}
        requests.append(
            InferenceRequest(
                prompt=prompt,
                input_len=input_len,
                output_len=output_len,
                metadata=metadata,
                request_id=f"synthetic-{idx:05d}",
            )
        )

    return requests


def prepare_requests(
    dataset_path: Optional[Union[str, Path]] = None,
    input_len: Optional[int] = None,
    output_len: Optional[int] = None,
    num_samples: Optional[int] = None,
    seed: int = 0,
    prompt_template: str | None = None,
) -> List[InferenceRequest]:
    """
    根据用户输入加载或生成请求。

    Args:
        dataset_path: JSON/JSONL 数据集路径
        input_len: 合成请求输入长度
        output_len: 合成请求输出长度
        num_samples: 请求数量
        seed: 随机种子
        prompt_template: 自定义提示模板
    """
    if dataset_path:
        return load_requests_from_file(dataset_path, num_samples=num_samples)

    if input_len is None or output_len is None:
        raise ValueError("未提供数据集时，必须指定 input_len 与 output_len")

    return build_synthetic_requests(
        num_samples=num_samples or 10,
        input_len=input_len,
        output_len=output_len,
        prompt_template=prompt_template,
        seed=seed,
    )


def iter_requests(requests: Sequence[InferenceRequest]) -> Iterable[InferenceRequest]:
    """统一的请求迭代器，用于 streaming/分批场景。"""
    return iter(requests)


def _load_from_json_like(path: Path, is_plain_json: bool) -> List[InferenceRequest]:
    requests: List[InferenceRequest] = []
    if is_plain_json:
        with path.open("r", encoding="utf-8") as fh:
            content = json.load(fh)
        entries = _extract_entries(content)
        for entry in entries:
            requests.append(_normalize_entry(entry))
    else:  # jsonl / ndjson
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                requests.append(_normalize_entry(entry))
    return requests


def _extract_entries(content: Any) -> List[Any]:
    if isinstance(content, list):
        return content
    if isinstance(content, dict):
        for key in ("requests", "data", "items"):
            if key in content and isinstance(content[key], list):
                return content[key]
    raise ValueError("JSON 数据格式不受支持，期望列表或包含 requests/data/items 的对象")


def _normalize_entry(entry: Any) -> InferenceRequest:
    if isinstance(entry, InferenceRequest):
        return entry

    if isinstance(entry, (list, tuple)) and len(entry) >= 1:
        prompt = str(entry[0])
        input_len = int(entry[1]) if len(entry) > 1 else len(prompt.split())
        output_len = int(entry[2]) if len(entry) > 2 else 32
        return InferenceRequest(
            prompt=prompt,
            input_len=input_len,
            output_len=output_len,
            metadata={"source": "dataset", "format": "list"},
        )

    if isinstance(entry, dict):
        prompt = _coalesce(entry, ["prompt", "input", "text"], "")
        prompt_len = int(
            _coalesce(entry, ["prompt_len", "input_len"], len(prompt.split()))
        )
        output_len = int(
            _coalesce(entry, ["output_len", "max_new_tokens"], 32))
        metadata = dict(entry)
        nested_metadata = metadata.get("metadata")
        if isinstance(nested_metadata, dict):
            for key, value in nested_metadata.items():
                metadata.setdefault(str(key), value)
        return InferenceRequest(
            prompt=prompt,
            input_len=prompt_len,
            output_len=output_len,
            metadata=metadata,
            request_id=str(_coalesce(entry, ["request_id", "id"], "")) or None,
            priority=int(_coalesce(entry, ["priority"], 0) or 0),
            timeout_s=(
                float(_coalesce(entry, ["timeout_s", "timeout"], 0) or 0) or None
            ),
        )

    prompt = str(entry)
    return InferenceRequest(
        prompt=prompt,
        input_len=len(prompt.split()),
        output_len=32,
        metadata={"source": "dataset_line"},
    )


def _coalesce(entry: dict[str, Any], keys: List[str], default: Any) -> Any:
    for key in keys:
        if key in entry:
            return entry[key]
    return default


def _ensure_request_ids(
    requests: Sequence[InferenceRequest],
    prefix: str,
) -> List[InferenceRequest]:
    normalized: List[InferenceRequest] = list(requests)
    for idx, req in enumerate(normalized):
        if req.request_id:
            continue
        req.request_id = f"{prefix}-{idx:05d}"
    return normalized
