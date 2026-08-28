# SPDX-License-Identifier: Apache-2.0
"""
统一推理框架入口。

保留脚本层兼容 API，但内部已经收敛到：
- baseline 参考路径
- fusion_infer 主线
- legacy engine 名称映射为 fusion_infer experimental presets
"""
from __future__ import annotations

import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
# 使用 routeinfra 包（需 pip install -e . 或 PYTHONPATH 包含项目根）

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from routeinfra.core.presets import merge_preset_extra, preset_choices, resolve_framework_selection


class InferenceFramework(str, Enum):
    """支持的推理框架。"""
    BASELINE = "baseline"
    FUSION_INFER = "fusion_infer"
    VLLM_FLEXKV = "vllm_flexkv"
    NATIVE_VLLM = "native_vllm"


class ParallelStrategy(str, Enum):
    """并行策略。"""
    NONE = "none"
    TENSOR_PARALLEL = "tensor_parallel"
    PIPELINE_PARALLEL = "pipeline_parallel"
    DATA_PARALLEL = "data_parallel"
    PD_SEPARATION = "pd_separation"
    HYBRID = "hybrid"


@dataclass
class InferenceConfig:
    """统一推理配置，映射到 EngineRunConfig。"""
    framework: InferenceFramework = InferenceFramework.FUSION_INFER
    preset: Optional[str] = "research"
    parallel_strategy: ParallelStrategy = ParallelStrategy.NONE
    model_path: str = ""
    tokenizer_path: Optional[str] = None
    trust_remote_code: bool = False
    dtype: str = "float16"
    batch_size: int = 1
    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    gpu_memory_utilization: float = 0.8
    max_model_len: int = 2048
    use_compile: bool = False
    use_amp: bool = True
    compile_backend: str = "inductor"
    attn_implementation: str = "sdpa"  # sdpa | flash_attention_2 | eager | auto
    compile_mode: str = "default"  # default | reduce-overhead | max-autotune
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    # FlexKV 配置（用于 fusion_infer、vllm_flexkv）
    flexkv_endpoint: Optional[str] = None
    flexkv_config_path: Optional[str] = None
    flexkv_model_config: Optional[Dict[str, Any]] = None
    use_in_memory_kv_cache: bool = True  # FusionInfer 默认启用，便于 decode-only 加速
    schedule_policy: str = "length_asc"  # fifo|sjf|lpm|length_asc，length_asc 实测 +16% tok/s
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class InferenceResult:
    """推理结果。"""
    elapsed_time: float
    input_tokens: List[int]
    output_tokens: List[int]
    outputs: List[str]
    memory_usage: Optional[Dict[str, float]] = None
    config: Optional[InferenceConfig] = None
    metadata: Optional[Dict[str, Any]] = None
    request_metrics: List[Dict[str, Any]] = field(default_factory=list)


def _build_engine_run_config(config: InferenceConfig) -> "EngineRunConfig":
    """将 InferenceConfig 转为 EngineRunConfig。"""
    from routeinfra.core.engines.base import EngineRunConfig

    framework_name, legacy_preset = resolve_framework_selection(config.framework.value)
    preset_name = legacy_preset or config.preset
    extra = merge_preset_extra(preset_name, config.extra)
    extra["use_in_memory_kv_cache"] = config.use_in_memory_kv_cache
    extra["prefetch_min_tokens"] = extra.get("prefetch_min_tokens", 32)
    extra["schedule_policy"] = config.schedule_policy or extra.get("schedule_policy", "length_asc")
    extra["tokenize_max_workers"] = extra.get("tokenize_max_workers", 2)
    if config.flexkv_endpoint:
        extra["flexkv_endpoint"] = config.flexkv_endpoint
    if config.flexkv_config_path:
        extra["flexkv_config_path"] = config.flexkv_config_path
    if config.flexkv_model_config:
        extra["flexkv_model_config"] = config.flexkv_model_config

    return EngineRunConfig(
        engine=framework_name,
        model_path=config.model_path,
        tokenizer_path=config.tokenizer_path,
        trust_remote_code=config.trust_remote_code,
        dtype=config.dtype,
        batch_size=config.batch_size,
        max_new_tokens=config.max_new_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        gpu_memory_utilization=config.gpu_memory_utilization,
        max_model_len=config.max_model_len,
        use_compile=config.use_compile,
        use_amp=config.use_amp,
        compile_backend=config.compile_backend,
        attn_implementation=config.attn_implementation,
        compile_mode=config.compile_mode,
        tensor_parallel_size=config.tensor_parallel_size,
        pipeline_parallel_size=config.pipeline_parallel_size,
        extra=extra,
    )


def load_requests(
    dataset_path: Optional[str] = None,
    input_len: Optional[int] = None,
    output_len: Optional[int] = None,
    num_samples: Optional[int] = None,
    seed: int = 0,
) -> List[Tuple[str, int, int]]:
    """
    加载推理请求（从数据集或生成合成数据）。

    Returns:
        [(prompt, input_len, output_len), ...]
    """
    from routeinfra.core.data import prepare_requests

    requests = prepare_requests(
        dataset_path=dataset_path,
        input_len=input_len,
        output_len=output_len,
        num_samples=num_samples,
        seed=seed,
    )
    return [(req.prompt, req.input_len, req.output_len) for req in requests]


class BaseInferenceEngine(ABC):
    """推理引擎基类。"""

    @abstractmethod
    def load_model(self) -> None:
        """加载模型。"""

    @abstractmethod
    def load_tokenizer(self) -> None:
        """加载 tokenizer。"""

    @abstractmethod
    def run_inference(
        self, requests: List[Tuple[str, int, int]]
    ) -> InferenceResult:
        """执行推理。"""

    def cleanup(self) -> None:
        """清理资源。"""


class UnifiedInferenceRunner:
    """统一推理运行器：使用 core.engines 注册的引擎执行推理。"""

    def __init__(self, config: InferenceConfig):
        self.config = config
        self.engine = None

    def _get_engine(self):
        """按需创建并返回引擎实例。"""
        if self.engine is not None:
            return self.engine

        from routeinfra.core.engines import get_engine_class

        run_config = _build_engine_run_config(self.config)
        framework_name, _ = resolve_framework_selection(self.config.framework.value)
        engine_cls = get_engine_class(framework_name)
        if engine_cls is None:
            raise ValueError(
                f"未找到引擎: {framework_name}，"
                "可用: baseline, fusion_infer"
            )
        self.engine = engine_cls(run_config)
        self.engine.setup()
        return self.engine

    def _longest_common_prefix(self, prompts: List[str]) -> str:
        if not prompts:
            return ""
        prefix = prompts[0]
        for p in prompts[1:]:
            while not p.startswith(prefix) and prefix:
                prefix = prefix[:-1]
        return prefix

    def run_inference(
        self, requests: List[Tuple[str, int, int]]
    ) -> InferenceResult:
        """执行推理。"""
        from routeinfra.core.data import InferenceRequest

        engine = self._get_engine()
        if (
            resolve_framework_selection(self.config.framework.value)[0] == "fusion_infer"
            and hasattr(engine, "warmup_kv_cache")
            and len(requests) > 0
        ):
            prompts = [p for p, _, _ in requests]
            shared = self._longest_common_prefix(prompts)
            if len(shared.strip()) >= 20:
                n = engine.warmup_kv_cache([shared.strip()])
                if n > 0:
                    pass  # warmup ok
        normalized = [
            InferenceRequest(
                prompt=p,
                input_len=il,
                output_len=ol,
                request_id=f"runner-{idx:05d}",
            )
            for idx, (p, il, ol) in enumerate(requests)
        ]
        result = engine.generate(normalized)
        return InferenceResult(
            elapsed_time=result.elapsed_time,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            outputs=result.outputs,
            memory_usage=result.memory_usage,
            config=self.config,
            metadata=result.metadata,
            request_metrics=[item.to_dict() for item in result.request_metrics],
        )

    def cleanup(self) -> None:
        """清理引擎资源。"""
        if self.engine is not None:
            self.engine.teardown()
            self.engine = None


def main() -> int:
    """CLI 入口，支持 --use-compile、--use-amp 等计算图优化参数。"""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="统一推理框架",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", type=str, help="数据集 JSON 路径")
    parser.add_argument(
        "--input-len", type=int, help="合成数据输入长度（无 dataset 时必填）"
    )
    parser.add_argument(
        "--output-len", type=int, help="合成数据输出长度（无 dataset 时必填）"
    )
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument(
        "--framework", type=str, default="fusion_infer",
        choices=["baseline", "fusion_infer", "mooncake", "sglang", "vllm_flexkv", "native_vllm", "vllm_style"],
        help="推理框架: baseline, fusion_infer；旧引擎名将映射为 fusion_infer preset",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="research",
        choices=preset_choices(),
        help="FusionInfer preset；旧引擎名优先映射到对应 experimental preset",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="批量推理大小")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--flexkv-endpoint", type=str, default=None, help="FlexKV 服务端点")
    parser.add_argument("--flexkv-config-path", type=str, default=None, help="FlexKV 配置文件路径")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--use-compile", action="store_true", help="启用 torch.compile 图优化")
    parser.add_argument(
        "--no-use-amp",
        action="store_true",
        help="禁用自动混合精度",
    )
    parser.add_argument(
        "--compile-backend",
        type=str,
        default="inductor",
        help="torch.compile 后端",
    )
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default="sdpa",
        choices=["auto", "sdpa", "flash_attention_2", "eager"],
        help="注意力实现: sdpa(默认), flash_attention_2, eager, auto",
    )
    parser.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        choices=["default", "reduce-overhead", "max-autotune"],
        help="torch.compile 模式: reduce-overhead 对 decode 友好",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1, help="张量并行 GPU 数")
    parser.add_argument("--pipeline-parallel-size", type=int, default=1, help="流水线并行 stage 数")
    parser.add_argument("--output-metrics", type=str, default=None, help="将指标写入 JSON 文件")
    parser.add_argument(
        "--use-in-memory-kv-cache",
        action="store_true",
        default=True,
        help="FusionInfer 启用内存 KV 缓存（默认）",
    )
    parser.add_argument(
        "--no-use-in-memory-kv-cache",
        action="store_false",
        dest="use_in_memory_kv_cache",
        help="禁用 FusionInfer 内存 KV 缓存",
    )
    parser.add_argument(
        "--schedule-policy",
        type=str,
        default="length_asc",
        choices=["fifo", "sjf", "lpm", "length_asc", "length_desc", "prefix_chain", "length_asc_prefix_chain"],
        help="请求调度策略；FusionInfer 主线默认 length_asc，实验 preset 可覆盖",
    )
    args = parser.parse_args()

    if not args.dataset and (args.input_len is None or args.output_len is None):
        parser.error("需提供 --dataset 或 --input-len 与 --output-len")

    framework_value, legacy_preset = resolve_framework_selection(args.framework)
    framework = InferenceFramework(framework_value)
    preset_name = legacy_preset or args.preset

    config = InferenceConfig(
        framework=framework,
        preset=preset_name,
        model_path=args.model,
        tokenizer_path=args.tokenizer,
        trust_remote_code=args.trust_remote_code,
        dtype=args.dtype,
        batch_size=getattr(args, "batch_size", 1),
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        use_compile=args.use_compile,
        use_amp=not args.no_use_amp,
        compile_backend=args.compile_backend,
        attn_implementation=getattr(args, "attn_implementation", "sdpa"),
        compile_mode=getattr(args, "compile_mode", "default"),
        tensor_parallel_size=getattr(args, "tensor_parallel_size", 1),
        pipeline_parallel_size=getattr(args, "pipeline_parallel_size", 1),
        flexkv_endpoint=getattr(args, "flexkv_endpoint", None),
        flexkv_config_path=getattr(args, "flexkv_config_path", None),
        use_in_memory_kv_cache=getattr(args, "use_in_memory_kv_cache", True),
        schedule_policy=getattr(args, "schedule_policy", "length_asc"),
    )

    if args.dataset:
        reqs = load_requests(dataset_path=args.dataset, num_samples=args.num_samples)
    else:
        reqs = load_requests(
            input_len=args.input_len,
            output_len=args.output_len,
            num_samples=args.num_samples,
        )

    runner = UnifiedInferenceRunner(config)
    try:
        result = runner.run_inference(reqs)
        total_in = sum(result.input_tokens)
        total_out = sum(result.output_tokens)
        elapsed = result.elapsed_time
        throughput = len(reqs) / elapsed if elapsed > 0 else 0
        tps = (total_in + total_out) / elapsed if elapsed > 0 else 0
        print(f"✅ 推理完成")
        print(f"  Framework:         {config.framework.value}")
        print(f"  Preset:            {config.preset}")
        print(f"  Elapsed time:      {elapsed:.3f}s")
        print(f"  Throughput:        {throughput:.2f} requests/s")
        print(f"  Tokens/s:          {tps:.2f} tokens/s")
        print(f"  Prompt_num_tokens: {total_in}")
        print(f"  Total_num_tokens:  {total_in + total_out}")
        if result.metadata:
            print(f"  Execution mode:    {result.metadata.get('execution_mode')}")
            print(f"  Cache policy:      {result.metadata.get('cache_policy')}")
        if result.outputs:
            print("\n首个输出示例:")
            print(result.outputs[0][:200] + ("..." if len(result.outputs[0]) > 200 else ""))
        out_path = getattr(args, "output_metrics", None)
        if out_path:
            import json

            metrics = {
                "preset": config.preset,
                "elapsed_time": elapsed,
                "throughput": throughput,
                "tokens_per_second": tps,
                "prompt_num_tokens": total_in,
                "total_num_tokens": total_in + total_out,
                "num_requests": len(reqs),
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "metadata": result.metadata,
                "request_metrics": result.request_metrics,
            }
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
            print(f"\n指标已写入: {out_path}")
        return 0
    finally:
        runner.cleanup()


if __name__ == "__main__":
    import sys

    sys.exit(main())
