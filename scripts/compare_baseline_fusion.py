# SPDX-License-Identifier: Apache-2.0
"""
Baseline vs FusionInfer 系统对比测试。

在小数据集上对 baseline（core/engines/baseline.py）与 fusion_infer 引擎
进行推理耗时、吞吐量、tokens/s 等指标的系统对比，输出对比报告。

严格对比模式：temperature=0 确定性、固定 seed、一致 token 计数。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _longest_common_prefix(prompts: List[str]) -> str:
    """提取 prompts 的最长公共前缀（按字符）。"""
    if not prompts:
        return ""
    prefix = prompts[0]
    for p in prompts[1:]:
        while not p.startswith(prefix) and prefix:
            prefix = prefix[:-1]
    return prefix

# 默认小数据集
DEFAULT_DATASET = "data/testdata_tiny.json"
DEFAULT_NUM_SAMPLES = 10


@dataclass
class RunMetrics:
    """单次运行的指标。"""
    framework: str
    elapsed_time: float
    num_requests: int
    input_tokens: int
    output_tokens: int
    throughput: float
    tokens_per_second: float
    success: bool
    error: str | None = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_requests(
    dataset_path: str | None,
    num_samples: int,
) -> List[Tuple[str, int, int]]:
    """加载推理请求。"""
    from routeinfra.core.data import prepare_requests

    path = dataset_path or str(Path(_PROJECT_ROOT) / DEFAULT_DATASET)
    if not Path(path).is_absolute():
        path = str(Path(_PROJECT_ROOT) / path)
    requests = prepare_requests(dataset_path=path, num_samples=num_samples)
    return [(r.prompt, r.input_len, r.output_len) for r in requests]


def run_single_framework(
    framework: str,
    model_path: str,
    requests: List[Tuple[str, int, int]],
    tokenizer_path: str | None,
    trust_remote_code: bool,
    batch_size: int,
    max_new_tokens: int,
    temperature: float = 0.0,
    seed: int | None = None,
    use_in_memory_kv_cache: bool = False,
    warmup_prefixes: List[str] | None = None,
) -> RunMetrics:
    """运行单个框架并收集指标。"""
    from routeinfra.core.data import InferenceRequest
    from routeinfra.core.engines import get_engine_class
    from routeinfra.core.engines.base import EngineRunConfig

    if seed is not None:
        random.seed(seed)
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass

    engine_cls = get_engine_class(framework)
    if engine_cls is None:
        return RunMetrics(
            framework=framework,
            elapsed_time=0.0,
            num_requests=0,
            input_tokens=0,
            output_tokens=0,
            throughput=0.0,
            tokens_per_second=0.0,
            success=False,
            error=f"未找到引擎: {framework}",
        )

    extra: Dict[str, Any] = {"prefetch_min_tokens": 32, "schedule_policy": "length_asc"}
    extra["use_in_memory_kv_cache"] = use_in_memory_kv_cache

    config = EngineRunConfig(
        engine=framework,
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        trust_remote_code=trust_remote_code,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=1.0 if temperature == 0 else 0.9,
        extra=extra,
    )
    normalized = [
        InferenceRequest(prompt=p, input_len=il, output_len=ol)
        for p, il, ol in requests
    ]

    try:
        engine = engine_cls(config)
        engine.setup()
        if (
            framework == "fusion_infer"
            and use_in_memory_kv_cache
            and warmup_prefixes
            and hasattr(engine, "warmup_kv_cache")
        ):
            n = engine.warmup_kv_cache(warmup_prefixes)
            if n > 0:
                pass  # warmup ok
        result = engine.generate(normalized)
        engine.teardown()

        total_in = sum(result.input_tokens)
        total_out = sum(result.output_tokens)
        elapsed = result.elapsed_time
        throughput = len(requests) / elapsed if elapsed > 0 else 0.0
        tps = (total_in + total_out) / elapsed if elapsed > 0 else 0.0

        return RunMetrics(
            framework=framework,
            elapsed_time=elapsed,
            num_requests=len(requests),
            input_tokens=total_in,
            output_tokens=total_out,
            throughput=throughput,
            tokens_per_second=tps,
            success=True,
        )
    except Exception as e:
        return RunMetrics(
            framework=framework,
            elapsed_time=0.0,
            num_requests=len(requests),
            input_tokens=0,
            output_tokens=0,
            throughput=0.0,
            tokens_per_second=0.0,
            success=False,
            error=str(e),
        )


def print_comparison(baseline_metrics: RunMetrics, fusion_metrics: RunMetrics) -> None:
    """打印对比结果。"""
    print("\n" + "=" * 70)
    print("Baseline vs FusionInfer 系统对比")
    print("=" * 70)

    for name, m in [("Baseline", baseline_metrics), ("FusionInfer", fusion_metrics)]:
        print(f"\n【{name}】")
        if not m.success:
            print(f"  ❌ 失败: {m.error}")
            continue
        print(f"  耗时:           {m.elapsed_time:.3f}s")
        print(f"  请求数:         {m.num_requests}")
        print(f"  输入 tokens:    {m.input_tokens}")
        print(f"  输出 tokens:    {m.output_tokens}")
        print(f"  吞吐量:         {m.throughput:.2f} req/s")
        print(f"  Tokens/s:       {m.tokens_per_second:.2f} tok/s")

    if baseline_metrics.success and fusion_metrics.success:
        print("\n【对比】")
        t_ratio = fusion_metrics.elapsed_time / baseline_metrics.elapsed_time
        tp_ratio = fusion_metrics.throughput / baseline_metrics.throughput
        tps_ratio = fusion_metrics.tokens_per_second / baseline_metrics.tokens_per_second
        print(f"  耗时比 (Fusion/Baseline):     {t_ratio:.3f}x")
        print(f"  吞吐比 (Fusion/Baseline):     {tp_ratio:.3f}x")
        print(f"  Tokens/s 比 (Fusion/Baseline): {tps_ratio:.3f}x")
        if tps_ratio > 1.0:
            print("  → FusionInfer Tokens/s 更高")
        elif tps_ratio < 1.0:
            print("  → Baseline Tokens/s 更高")
        else:
            print("  → 性能相当")

    print("\n" + "=" * 70)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Baseline vs FusionInfer 系统对比测试",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="模型路径",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET,
        help="数据集路径（默认: data/testdata_tiny.json）",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help=f"采样数量（默认: 数据集全部或 {DEFAULT_NUM_SAMPLES}）",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Tokenizer 路径（默认同 model）",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="信任远程代码",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="批量大小",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="最大生成 token 数",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="采样温度，0 为确定性（严格对比推荐）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子，用于可复现",
    )
    parser.add_argument(
        "--use-in-memory-kv-cache",
        action="store_true",
        default=True,
        help="FusionInfer 使用内存 KV 缓存（默认启用）",
    )
    parser.add_argument(
        "--no-use-in-memory-kv-cache",
        action="store_false",
        dest="use_in_memory_kv_cache",
        help="禁用 FusionInfer 内存 KV 缓存",
    )
    parser.add_argument(
        "--shared-prefix",
        type=str,
        default=None,
        help="共享 prefix 文本（默认从 prompts 自动提取最长公共前缀）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="将对比结果写入 JSON 文件",
    )
    args = parser.parse_args()

    num_samples = args.num_samples or DEFAULT_NUM_SAMPLES
    requests = load_requests(args.dataset, num_samples)
    if not requests:
        print("错误: 未加载到任何请求，请检查数据集路径")
        return 1

    print(f"加载了 {len(requests)} 个请求")
    print(f"模型: {args.model}")
    print(f"数据集: {args.dataset}")
    print(f"严格模式: temperature={args.temperature}, seed={args.seed}")

    warmup_prefixes = None
    if args.shared_prefix:
        warmup_prefixes = [args.shared_prefix.strip()]
    else:
        prompts_only = [p for p, _, _ in requests]
        shared = _longest_common_prefix(prompts_only)
        if len(shared.strip()) >= 20:
            warmup_prefixes = [shared.strip()]
            print(f"自动提取共享 prefix 长度: {len(shared)} 字符")
    if warmup_prefixes:
        print(f"FusionInfer 将 warmup KV 缓存: {len(warmup_prefixes)} 个 prefix")

    # 单轮严格对比
    print("\n--- 运行 Baseline ---")
    baseline_metrics = run_single_framework(
        framework="baseline",
        model_path=args.model,
        requests=requests,
        tokenizer_path=args.tokenizer,
        trust_remote_code=args.trust_remote_code,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.seed,
        use_in_memory_kv_cache=True,
    )

    print("\n--- 运行 FusionInfer ---")
    fusion_metrics = run_single_framework(
        framework="fusion_infer",
        model_path=args.model,
        requests=requests,
        tokenizer_path=args.tokenizer,
        trust_remote_code=args.trust_remote_code,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.seed,
        use_in_memory_kv_cache=args.use_in_memory_kv_cache,
        warmup_prefixes=warmup_prefixes,
    )

    print_comparison(baseline_metrics, fusion_metrics)

    if args.output:
        out = {
            "baseline": baseline_metrics.to_dict(),
            "fusion_infer": fusion_metrics.to_dict(),
            "num_requests": len(requests),
            "dataset": args.dataset,
            "model": args.model,
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存: {args.output}")

    return 0 if (baseline_metrics.success and fusion_metrics.success) else 1


if __name__ == "__main__":
    sys.exit(main())
