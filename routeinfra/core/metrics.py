# SPDX-License-Identifier: Apache-2.0
"""
性能指标与结果汇总模块。

该模块在 P2 阶段提供最小可用实现，用于统一
推理/并行/测试等场景的吞吐量统计与展示。
"""

from __future__ import annotations

import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence, TYPE_CHECKING, Optional

if TYPE_CHECKING:  # pragma: no cover
    from routeinfra.core.engines.base import EngineRunResult


@dataclass
class PerformanceMetrics:
    """通用性能指标对象。"""

    name: str
    elapsed_time: float
    num_requests: int
    input_tokens: int
    output_tokens: int
    metadata: Dict[str, Any] | None = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def prompt_num_tokens(self) -> int:
        """输入 prompt 的 token 数。"""
        return self.input_tokens

    @property
    def requests_per_second(self) -> float:
        if self.elapsed_time <= 0:
            return 0.0
        return self.num_requests / self.elapsed_time

    @property
    def throughput(self) -> float:
        """吞吐量 (requests/s)。"""
        return self.requests_per_second

    @property
    def tokens_per_second(self) -> float:
        if self.elapsed_time <= 0:
            return 0.0
        return self.total_tokens / self.elapsed_time

    def to_report_dict(self) -> Dict[str, Any]:
        """标准化指标报告：Elapsed time, Throughput, Tokens/s, Prompt_num_tokens, Total_num_tokens。"""
        return {
            "elapsed_time": self.elapsed_time,
            "throughput": self.throughput,
            "tokens_per_second": self.tokens_per_second,
            "prompt_num_tokens": self.prompt_num_tokens,
            "total_num_tokens": self.total_tokens,
            "num_requests": self.num_requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


class MetricsCollector:
    """收集多组指标并提供汇总接口。"""

    def __init__(self) -> None:
        self._records: List[PerformanceMetrics] = []

    def add(self, metrics: PerformanceMetrics) -> None:
        self._records.append(metrics)

    def extend(self, metrics: Iterable[PerformanceMetrics]) -> None:
        self._records.extend(metrics)

    @property
    def records(self) -> Sequence[PerformanceMetrics]:
        return tuple(self._records)


def format_duration(seconds: float) -> str:
    """将秒数格式化为易读字符串。"""
    if seconds < 60:
        return f"{seconds:.2f} 秒"
    if seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f} 分钟"
    hours = seconds / 3600
    return f"{hours:.2f} 小时"


def print_performance_summary(
    metrics: PerformanceMetrics | Sequence[PerformanceMetrics],
    title: str | None = None,
) -> None:
    """
    打印单条或多条性能指标。

    Args:
        metrics: PerformanceMetrics 或其序列
        title: 可选标题
    """
    if isinstance(metrics, PerformanceMetrics):
        metrics_list: Sequence[PerformanceMetrics] = [metrics]
    else:
        metrics_list = list(metrics)

    if not metrics_list:
        print("无可用指标")
        return

    if title:
        print("\n" + "=" * 60)
        print(title)
        print("=" * 60)

    for record in metrics_list:
        print(f"\n[{record.name}]")
        print(f"  Elapsed time:      {record.elapsed_time:.3f}s ({format_duration(record.elapsed_time)})")
        print(f"  Throughput:        {record.throughput:.2f} requests/s")
        print(f"  Tokens/s:          {record.tokens_per_second:.2f} tokens/s")
        print(f"  Prompt_num_tokens: {record.prompt_num_tokens}")
        print(f"  Total_num_tokens:  {record.total_tokens}")
        print(f"  Requests:          {record.num_requests}")

    print("\n" + "=" * 60)


def summarize_engine_result(
    result: "EngineRunResult",
    title: Optional[str] = None,
    output_path: Optional[Path | str] = None,
) -> None:
    """打印 EngineRunResult 并可选写入结果文件。"""
    name = title or result.metadata.get("framework") or "Engine Result"
    metrics = result.to_metrics(name)
    print_performance_summary(metrics, title=name)

    if result.memory_usage:
        print("\n💾 内存使用情况:")
        for key, value in result.memory_usage.items():
            print(f"  {key}: {value:.2f}GB")

    if result.metadata:
        extra = {k: v for k, v in result.metadata.items() if v is not None}
        if extra:
            print("\nℹ️  元数据:")
            for key, value in extra.items():
                print(f"  {key}: {value}")

    if output_path:
        save_engine_result(result, output_path)


def engine_result_to_dict(result: "EngineRunResult") -> Dict[str, Any]:
    """将 EngineRunResult 转换为 JSON 友好的字典。"""
    return {
        "elapsed_time": result.elapsed_time,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "outputs": result.outputs,
        "memory_usage": result.memory_usage or {},
        "metadata": result.metadata,
        "request_metrics": [item.to_dict() for item in result.request_metrics],
    }


def save_engine_result(
    result: "EngineRunResult",
    output_path: Path | str,
) -> Path:
    """保存 EngineRunResult 为 JSON 文件。"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = engine_result_to_dict(result)
    path.write_text(json.dumps(data, ensure_ascii=False,
                    indent=2), encoding="utf-8")
    return path
