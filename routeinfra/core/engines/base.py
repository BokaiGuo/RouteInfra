# SPDX-License-Identifier: Apache-2.0
"""
引擎适配基础接口。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch

from routeinfra.core.data import InferenceRequest
from routeinfra.core.metrics import PerformanceMetrics
from routeinfra.core.runtime_metrics import RequestRunMetrics


@dataclass
class EngineRunConfig:
    """统一的引擎运行配置。"""

    engine: str
    model_path: str
    tokenizer_path: Optional[str] = None
    trust_remote_code: bool = False
    dtype: str = "float16"
    batch_size: int = 1
    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    device: str = "cuda"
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
    compile_mode: str = "default"  # default | reduce-overhead | max-autotune
    attn_implementation: str = "sdpa"  # sdpa | flash_attention_2 | eager | auto
    # 并行：tensor_parallel_size / pipeline_parallel_size > 1 时使用 device_map
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EngineRunResult:
    """标准化推理结果。

    指标：elapsed_time, throughput(req/s), tokens/s, prompt_num_tokens, total_num_tokens。
    """

    elapsed_time: float
    input_tokens: List[int]
    output_tokens: List[int]
    outputs: List[str]
    raw_outputs: Optional[List[Any]] = None
    memory_usage: Optional[Dict[str, float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    request_metrics: List[RequestRunMetrics] = field(default_factory=list)

    @property
    def prompt_num_tokens(self) -> int:
        """输入 prompt 的 token 数。"""
        return sum(self.input_tokens)

    @property
    def total_num_tokens(self) -> int:
        """总 token 数（输入 + 输出）。"""
        return sum(self.input_tokens) + sum(self.output_tokens)

    @property
    def throughput(self) -> float:
        """吞吐量 (requests/s)。"""
        if self.elapsed_time <= 0:
            return 0.0
        return len(self.input_tokens) / self.elapsed_time

    @property
    def tokens_per_second(self) -> float:
        """每秒生成的 token 数 (tokens/s)。"""
        if self.elapsed_time <= 0:
            return 0.0
        return self.total_num_tokens / self.elapsed_time

    def to_metrics(self, name: str) -> PerformanceMetrics:
        m = dict(self.metadata)
        m.update({
            "prompt_num_tokens": self.prompt_num_tokens,
            "total_num_tokens": self.total_num_tokens,
            "throughput": self.throughput,
            "tokens_per_second": self.tokens_per_second,
        })
        return PerformanceMetrics(
            name=name,
            elapsed_time=self.elapsed_time,
            num_requests=len(self.input_tokens),
            input_tokens=sum(self.input_tokens),
            output_tokens=sum(self.output_tokens),
            metadata=m,
        )


class EngineAdapter(ABC):
    """所有引擎适配器的基类。"""

    engine_name: str = "base"

    def __init__(self, config: EngineRunConfig):
        self.config = config
        self.model = None
        self.tokenizer = None

    def setup(self) -> None:
        """加载必要资源。"""
        extra = getattr(self.config, "extra", None) or {}
        if not extra.get("disable_runtime_tuning", False):
            try:
                from routeinfra.core.inference import apply_inference_runtime_tuning
                apply_inference_runtime_tuning()
            except ImportError:
                pass
        if extra.get("apply_heterogeneous_runtime_tuning", True):
            try:
                from routeinfra.core.heterogeneous import apply_heterogeneous_runtime_tuning
                apply_heterogeneous_runtime_tuning(
                    tokenize_worker_affinity=extra.get("tokenize_worker_affinity"),
                    apply_gpu_tuning=False,
                )
            except ImportError:
                pass
        self.load_tokenizer()
        self.load_model()

    def teardown(self) -> None:
        """释放资源。"""
        if self.model is not None:
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run(self, requests: Sequence[InferenceRequest | Sequence[Any]]) -> EngineRunResult:
        normalized = self._normalize_requests(requests)
        self.setup()
        try:
            return self.generate(normalized)
        finally:
            self.teardown()

    @abstractmethod
    def load_model(self) -> None:
        """加载底层模型。"""

    @abstractmethod
    def load_tokenizer(self) -> None:
        """加载 tokenizer。"""

    @abstractmethod
    def generate(self, requests: Sequence[InferenceRequest]) -> EngineRunResult:
        """执行推理。"""

    def count_tokens(self, text: str) -> int:
        if self.tokenizer is None:
            return len(text.split())
        try:
            input_ids = self.tokenizer(text, return_tensors="pt").input_ids
            return len(input_ids[0])
        except Exception:
            return len(text.split())

    def _normalize_requests(
        self, requests: Sequence[InferenceRequest | Sequence[Any]]
    ) -> List[InferenceRequest]:
        normalized: List[InferenceRequest] = []
        for req in requests:
            if isinstance(req, InferenceRequest):
                normalized.append(req)
                continue
            if len(req) < 3:
                raise ValueError("请求格式必须为 (prompt, input_len, output_len)")
            prompt, input_len, output_len = req[:3]
            normalized.append(
                InferenceRequest(prompt=str(prompt), input_len=int(
                    input_len), output_len=int(output_len))
            )
        return normalized


def measure_latency(func):
    """简单的耗时装饰器（供子类复用）。"""

    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        outputs = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        return outputs, elapsed

    return wrapper
