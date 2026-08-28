# SPDX-License-Identifier: Apache-2.0
"""Reusable benchmark harness with request-level latency summaries."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence
from urllib.parse import urlparse
from uuid import uuid4

from routeinfra.core.data import (
    InferenceRequest,
    prepare_requests,
    summarize_inference_requests,
)
from routeinfra.core.engines import get_engine_class
from routeinfra.core.engines.base import EngineRunConfig
from routeinfra.core.presets import merge_preset_extra
from routeinfra.core.runtime_metrics import summarize_request_metrics

BENCHMARK_SCHEMA_VERSION = "2.0"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class BenchmarkCase:
    """Single benchmark case definition."""

    name: str
    model_path: str
    tokenizer_path: Optional[str] = None
    config_profile: Optional[str] = None
    config_path: Optional[str] = None
    framework: str = "fusion_infer"
    preset: Optional[str] = "research"
    dataset_path: Optional[str] = None
    input_len: Optional[int] = None
    output_len: Optional[int] = None
    num_samples: int = 8
    batch_size: int = 4
    max_new_tokens: int = 128
    enable_benchmark_warmup: bool = True
    trust_remote_code: bool = False
    dtype: str = "float16"
    device: str = "auto"
    temperature: float = 0.0
    top_p: float = 1.0
    parallel_strategy: str = "none"
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    gpu_memory_utilization: float = 0.8
    max_model_len: int = 4096
    swap_space: int = 2
    cpu_offload_gb: int = 0
    enforce_eager: bool = False
    use_compile: bool = False
    use_amp: bool = True
    compile_backend: str = "inductor"
    compile_mode: str = "default"
    attn_implementation: str = "sdpa"
    remote_kv_endpoint: Optional[str] = None
    remote_kv_model_config: Optional[Dict[str, Any]] = None
    remote_kv_dp_client_id: int = 0
    max_queue_size: Optional[int] = None
    request_timeout_s: Optional[float] = None
    schedule_policy: Optional[str] = None
    cache_policy: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def make_run_id() -> str:
    """Return a stable-enough benchmark run identifier."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]


def git_metadata(repo_root: Path | str = PROJECT_ROOT) -> Dict[str, Any]:
    """Return lightweight git provenance for benchmark artifacts."""
    root = Path(repo_root)
    commit = None
    branch = None
    dirty = None
    try:
        commit_proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        commit = commit_proc.stdout.strip() or None
        branch_proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        branch = branch_proc.stdout.strip() or None
        status_proc = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        )
        dirty = bool(status_proc.stdout.strip())
    except Exception:
        pass
    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": dirty,
    }


def _short_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _file_digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]


def _token_stats(values: Sequence[int]) -> Dict[str, Any]:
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


def _extract_hf_snapshot_id(path: Path) -> str | None:
    parts = path.parts
    if "snapshots" not in parts:
        return None
    index = parts.index("snapshots")
    if index + 1 >= len(parts):
        return None
    return parts[index + 1]


def _build_model_identity(model_path: str) -> Dict[str, Any]:
    raw_path = Path(model_path).expanduser()
    exists = raw_path.exists()
    resolved_path = raw_path.resolve(strict=False)
    identity: Dict[str, Any] = {
        "path": str(resolved_path),
        "exists": exists,
        "path_kind": (
            "file" if raw_path.is_file() else "directory" if raw_path.is_dir() else "missing"
        ),
        "path_digest": _short_digest(str(resolved_path)),
    }
    snapshot_id = _extract_hf_snapshot_id(resolved_path)
    if snapshot_id:
        identity["huggingface_snapshot_id"] = snapshot_id
    if exists:
        stat = raw_path.stat()
        identity["size_bytes"] = int(stat.st_size)
        identity["mtime_ns"] = int(stat.st_mtime_ns)
        if raw_path.is_file():
            identity["content_digest"] = _file_digest(raw_path)
        elif raw_path.is_dir():
            config_path = raw_path / "config.json"
            if config_path.is_file():
                identity["config_digest"] = _file_digest(config_path)
            weight_index_path = raw_path / "model.safetensors.index.json"
            if weight_index_path.is_file():
                identity["weight_index_digest"] = _file_digest(weight_index_path)
    return identity


def _query_nvidia_smi_topology() -> List[Dict[str, Any]]:
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,pci.bus_id,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return []

    devices: List[Dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = [item.strip() for item in line.split(",")]
        if len(parts) < 5:
            continue
        devices.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "pci_bus_id": parts[2],
                "memory_total_mb": int(float(parts[3])),
                "driver_version": parts[4],
            }
        )
    return devices


def hardware_snapshot() -> Dict[str, Any]:
    """Collect a minimal hardware snapshot for benchmark provenance."""
    snapshot: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    try:
        import torch

        snapshot["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            snapshot["gpu_name"] = torch.cuda.get_device_name(0)
            total_gb = torch.cuda.get_device_properties(0).total_memory / float(1024 ** 3)
            snapshot["gpu_total_memory_gb"] = round(total_gb, 3)
            snapshot["gpu_count"] = torch.cuda.device_count()
            devices = _query_nvidia_smi_topology()
            if not devices:
                devices = []
                for index in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(index)
                    devices.append(
                        {
                            "index": index,
                            "name": torch.cuda.get_device_name(index),
                            "memory_total_mb": int(props.total_memory / float(1024 ** 2)),
                            "multi_processor_count": int(getattr(props, "multi_processor_count", 0)),
                        }
                    )
            snapshot["gpu_topology"] = {
                "source": "nvidia-smi" if devices and "pci_bus_id" in devices[0] else "torch",
                "gpu_count": len(devices),
                "devices": devices,
            }
        else:
            snapshot["gpu_name"] = None
            snapshot["gpu_count"] = 0
            snapshot["gpu_topology"] = {
                "source": "torch",
                "gpu_count": 0,
                "devices": [],
            }
    except Exception:
        snapshot["cuda_available"] = False
        snapshot["gpu_name"] = None
        snapshot["gpu_count"] = 0
        snapshot["gpu_topology"] = {
            "source": "unavailable",
            "gpu_count": 0,
            "devices": [],
        }
    return snapshot


def _load_requests(case: BenchmarkCase) -> List[InferenceRequest]:
    requests = prepare_requests(
        dataset_path=case.dataset_path,
        input_len=case.input_len,
        output_len=case.output_len,
        num_samples=case.num_samples,
    )
    normalized: List[InferenceRequest] = []
    for idx, req in enumerate(requests):
        normalized.append(
            InferenceRequest(
                prompt=req.prompt,
                input_len=req.input_len,
                output_len=req.output_len,
                metadata=dict(req.metadata or {}),
                request_id=req.request_id or f"bench-{idx:05d}",
                priority=req.priority,
                timeout_s=case.request_timeout_s if case.request_timeout_s is not None else req.timeout_s,
            )
        )
    return normalized


def _remote_backend_mode(remote_kv_endpoint: str | None) -> str:
    endpoint = str(remote_kv_endpoint or "")
    if not endpoint:
        return "local_only"
    if endpoint.startswith("mock://"):
        return "mock"
    return "real"


def _remote_backend_identity(case: BenchmarkCase) -> Dict[str, Any] | None:
    endpoint = str(case.remote_kv_endpoint or "")
    if not endpoint:
        return None
    parsed = urlparse(endpoint)
    identity: Dict[str, Any] = {
        "backend_type": "mock_remote_kv" if endpoint.startswith("mock://") else "flexkv_kvdpclient",
        "endpoint": endpoint,
        "endpoint_digest": _short_digest(endpoint),
        "endpoint_scheme": parsed.scheme or "raw",
    }
    if parsed.scheme == "ipc":
        socket_path = parsed.path or endpoint.replace("ipc://", "", 1)
        identity["ipc_socket_path"] = socket_path
        identity["ipc_socket_exists"] = Path(socket_path).exists()
    elif parsed.scheme in {"http", "https", "tcp"}:
        identity["endpoint_host"] = parsed.hostname
        identity["endpoint_port"] = parsed.port
    if case.remote_kv_model_config:
        identity["model_config_digest"] = _short_digest(
            json.dumps(case.remote_kv_model_config, sort_keys=True, separators=(",", ":"))
        )
    return identity


def _longest_common_prefix(prompts: Sequence[str]) -> str:
    if not prompts:
        return ""
    prefix = prompts[0]
    for prompt in prompts[1:]:
        while prefix and not prompt.startswith(prefix):
            prefix = prefix[:-1]
    return prefix


def _maybe_warmup_cache(
    engine: Any,
    requests: Sequence[InferenceRequest],
    *,
    enabled: bool = True,
) -> Dict[str, Any]:
    info = {
        "warmup_applied": False,
        "warmup_prefix_count": 0,
        "shared_prefix_chars": 0,
    }
    if not enabled:
        return info
    if not hasattr(engine, "warmup_kv_cache") or not requests:
        return info
    shared = _longest_common_prefix([req.prompt for req in requests]).strip()
    info["shared_prefix_chars"] = len(shared)
    if len(shared) >= 20:
        warmed = engine.warmup_kv_cache([shared])
        info["warmup_prefix_count"] = int(warmed or 0)
        info["warmup_applied"] = bool(warmed)
    return info


def _build_run_config(case: BenchmarkCase) -> EngineRunConfig:
    if (
        case.remote_kv_endpoint
        and not str(case.remote_kv_endpoint).startswith("mock://")
        and not case.remote_kv_model_config
    ):
        raise ValueError(
            "真实远程 KV benchmark case 缺少 remote_kv_model_config；"
            "请提供 num_layers / num_kv_heads / head_size 等模型布局参数"
        )

    extra = merge_preset_extra(case.preset, case.extra)
    if case.schedule_policy is not None:
        extra["schedule_policy"] = case.schedule_policy
    if case.cache_policy is not None:
        if case.cache_policy == "remote_hybrid":
            extra["cache_policy"] = "local_native"
            extra["serving_mode"] = "prefetch"
            extra["use_remote_kv_put_back"] = True
        else:
            extra["cache_policy"] = case.cache_policy
    if case.remote_kv_endpoint:
        extra["remote_kv_endpoint"] = case.remote_kv_endpoint
    if case.remote_kv_model_config:
        remote_kv_model_config = dict(case.remote_kv_model_config)
        remote_kv_model_config.setdefault("dtype", case.dtype)
        remote_kv_model_config.setdefault("tp_size", int(case.tensor_parallel_size or 1))
        remote_kv_model_config.setdefault("dp_size", 1)
        extra["remote_kv_model_config"] = remote_kv_model_config
    if case.remote_kv_endpoint:
        extra["dp_client_id"] = int(case.remote_kv_dp_client_id or 0)
    if case.max_queue_size is not None:
        extra["hybrid_max_queue_size"] = case.max_queue_size
    return EngineRunConfig(
        engine=case.framework,
        model_path=case.model_path,
        tokenizer_path=case.tokenizer_path,
        trust_remote_code=case.trust_remote_code,
        dtype=case.dtype,
        device=case.device,
        batch_size=case.batch_size,
        max_new_tokens=case.max_new_tokens,
        temperature=case.temperature,
        top_p=case.top_p,
        parallel_strategy=case.parallel_strategy,
        tensor_parallel_size=case.tensor_parallel_size,
        pipeline_parallel_size=case.pipeline_parallel_size,
        gpu_memory_utilization=case.gpu_memory_utilization,
        max_model_len=case.max_model_len,
        swap_space=case.swap_space,
        cpu_offload_gb=case.cpu_offload_gb,
        enforce_eager=case.enforce_eager,
        use_compile=case.use_compile,
        use_amp=case.use_amp,
        compile_backend=case.compile_backend,
        compile_mode=case.compile_mode,
        attn_implementation=case.attn_implementation,
        extra=extra,
    )


def _validate_benchmark_result(case: BenchmarkCase, result: EngineRunResult) -> None:
    metadata = dict(result.metadata or {})
    if metadata.get("dummy_result"):
        reasons = metadata.get("dummy_result_reasons") or []
        if isinstance(reasons, str):
            reasons = [reasons]
        reason_suffix = ""
        if reasons:
            reason_suffix = f"; reasons={', '.join(str(item) for item in reasons)}"
        raise ValueError(
            f"benchmark case `{case.name}` produced dummy result and is rejected{reason_suffix}"
        )


def run_benchmark_case(
    case: BenchmarkCase,
    run_id: Optional[str] = None,
    generated_at: Optional[str] = None,
    git_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute one benchmark case and return a JSON-serializable record."""
    engine_cls = get_engine_class(case.framework)
    if engine_cls is None:
        raise ValueError(f"未找到引擎: {case.framework}")

    resolved_run_id = run_id or make_run_id()
    resolved_generated_at = generated_at or utc_now_iso()
    resolved_git_info = dict(git_info or git_metadata())
    observability_snapshot = None
    try:
        from routeinfra.core.observability import (
            export_observability_snapshot,
            record_request_metrics as record_request_observability,
            record_run_context,
            reset_observability,
            snapshot_observability,
        )
        reset_observability()
        record_run_context(
            tool="benchmark",
            config_profile=case.config_profile or case.preset,
            config_path=case.config_path,
            framework=case.framework,
            preset=case.preset,
        )
    except ImportError:
        export_observability_snapshot = None
        record_request_observability = None
        snapshot_observability = None
    requests = _load_requests(case)
    run_config = _build_run_config(case)
    engine = engine_cls(run_config)
    engine.setup()
    try:
        warmup_info = _maybe_warmup_cache(
            engine,
            requests,
            enabled=bool(case.enable_benchmark_warmup),
        )
        result = engine.generate(requests)
        _validate_benchmark_result(case, result)
    finally:
        engine.teardown()

    total_prompt_tokens = sum(result.input_tokens)
    total_output_tokens = sum(result.output_tokens)
    elapsed = result.elapsed_time
    tokens_per_second = (
        (total_prompt_tokens + total_output_tokens) / elapsed if elapsed > 0 else 0.0
    )
    throughput = len(result.outputs) / elapsed if elapsed > 0 else 0.0
    request_summary = summarize_request_metrics(result.request_metrics)
    if record_request_observability is not None:
        for item in result.request_metrics:
            record_request_observability(request_metrics=item, request_id=item.request_id)
    if export_observability_snapshot is not None:
        observability_snapshot = export_observability_snapshot("benchmark_case_result")
    elif snapshot_observability is not None:
        observability_snapshot = snapshot_observability()
    peak_memory_gb = None
    if result.memory_usage:
        peak_memory_gb = result.memory_usage.get("peak_gpu_gb")
        if peak_memory_gb is None:
            peak_memory_gb = result.memory_usage.get("peak_memory_gb")
    actual_prompt_tokens = [
        int(item.prompt_tokens)
        for item in result.request_metrics
        if getattr(item, "prompt_tokens", None) is not None
    ] or [int(value) for value in result.input_tokens]
    actual_output_tokens = [
        int(item.completion_tokens)
        for item in result.request_metrics
        if getattr(item, "completion_tokens", None) is not None
    ] or [int(value) for value in result.output_tokens]
    prepared_request_summary = summarize_inference_requests(
        requests,
        dataset_path=case.dataset_path,
    )
    remote_backend_mode = _remote_backend_mode(case.remote_kv_endpoint)
    remote_backend_identity = _remote_backend_identity(case)
    hardware = hardware_snapshot()

    return {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "provenance": {
            "run_id": resolved_run_id,
            "generated_at": resolved_generated_at,
            **resolved_git_info,
            **warmup_info,
            "config_profile": case.config_profile or case.preset,
            "config_path": case.config_path,
            "request_source": prepared_request_summary,
            "model_identity": _build_model_identity(case.model_path),
            "remote_backend_mode": remote_backend_mode,
            "remote_backend_identity": remote_backend_identity,
        },
        "case": asdict(case),
        "hardware": hardware,
        "metrics": {
            "elapsed_time_s": elapsed,
            "throughput_req_per_s": throughput,
            "tokens_per_second": tokens_per_second,
            "prompt_tokens": total_prompt_tokens,
            "output_tokens": total_output_tokens,
            "peak_memory_gb": peak_memory_gb,
            "actual_prompt_token_stats": _token_stats(actual_prompt_tokens),
            "actual_output_token_stats": _token_stats(actual_output_tokens),
            **request_summary,
        },
        "result_metadata": result.metadata,
        "observability": observability_snapshot,
        "request_metrics": [item.to_dict() for item in result.request_metrics],
    }


def run_benchmark_suite(
    cases: Iterable[BenchmarkCase],
    output_dir: Path | str,
) -> List[Dict[str, Any]]:
    """Run a suite and write raw JSON plus a summary CSV."""
    suite_output = Path(output_dir)
    suite_output.mkdir(parents=True, exist_ok=True)
    suite_run_id = make_run_id()
    generated_at = utc_now_iso()
    suite_git_info = git_metadata()
    records: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    for case in cases:
        record = run_benchmark_case(
            case,
            run_id=suite_run_id,
            generated_at=generated_at,
            git_info=suite_git_info,
        )
        records.append(record)
        safe_name = case.name.replace(" ", "_")
        (suite_output / f"{safe_name}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        summary_rows.append(
            {
                "schema_version": record["schema_version"],
                "run_id": record["provenance"]["run_id"],
                "git_commit": record["provenance"].get("git_commit") or "",
                "warmup_applied": record["provenance"]["warmup_applied"],
                "config_profile": record["provenance"].get("config_profile") or "",
                "config_path": record["provenance"].get("config_path") or "",
                "name": case.name,
                "framework": case.framework,
                "preset": case.preset or "",
                "model_path": case.model_path,
                "model_path_digest": (
                    record["provenance"].get("model_identity", {}).get("path_digest") or ""
                ),
                "dataset_path": case.dataset_path or "",
                "input_len": case.input_len if case.input_len is not None else "",
                "output_len": case.output_len if case.output_len is not None else "",
                "num_samples": case.num_samples,
                "batch_size": case.batch_size,
                "cache_policy": record["case"]["cache_policy"] or record["result_metadata"].get("cache_policy", ""),
                "schedule_policy": record["case"]["schedule_policy"] or record["result_metadata"].get("schedule_policy", ""),
                "remote_backend_mode": record["provenance"].get("remote_backend_mode") or "",
                "gpu_count": record["hardware"].get("gpu_count", 0),
                "actual_prompt_tokens_max": (
                    record["metrics"].get("actual_prompt_token_stats", {}).get("max") or 0
                ),
                **record["metrics"],
            }
        )

    suite_manifest = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "suite_run_id": suite_run_id,
        "generated_at": generated_at,
        **suite_git_info,
        "num_cases": len(records),
        "records": [Path(f"{case['case']['name'].replace(' ', '_')}.json").name for case in records],
    }
    (suite_output / "manifest.json").write_text(
        json.dumps(suite_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary_path = suite_output / "summary.csv"
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with summary_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
    return records
