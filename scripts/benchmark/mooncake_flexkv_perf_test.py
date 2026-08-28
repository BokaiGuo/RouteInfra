#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Mooncake + FlexKV 互补性能测试。

使用 data/testdata_tiny.json 与 model_path 进行对比：
- baseline: 基准
- fusion_infer: FIFO / length_asc
- mooncake: 原生 Mooncake（RadixTree + length_asc + pin_memory）
- mooncake+paged_kv: Mooncake + Paged KV
- mooncake+flexkv: FlexKV 远程 + Mooncake 本地（需 flexkv_endpoint）
"""

import argparse
import json
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))


def _clear_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_benchmark(
    model_path: str,
    dataset_path: str,
    framework: str,
    extra: dict,
    trust_remote_code: bool = False,
    warmup_prefixes: list = None,
) -> dict:
    """单次性能测试，返回指标。"""
    from routeinfra.core.data import InferenceRequest, prepare_requests
    from routeinfra.core.engines import get_engine_class
    from routeinfra.core.engines.base import EngineRunConfig

    path = Path(dataset_path)
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    reqs = prepare_requests(dataset_path=str(path))
    normalized = [
        InferenceRequest(prompt=r.prompt, input_len=r.input_len, output_len=r.output_len)
        for r in reqs
    ]

    config = EngineRunConfig(
        engine=framework,
        model_path=model_path,
        trust_remote_code=trust_remote_code,
        batch_size=4,
        max_new_tokens=64,
        temperature=0,
        extra=extra,
    )
    engine_cls = get_engine_class(framework)
    engine = engine_cls(config)
    engine.setup()

    if warmup_prefixes and hasattr(engine, "warmup_kv_cache"):
        try:
            engine.warmup_kv_cache(warmup_prefixes)
        except Exception:
            pass

    t0 = time.perf_counter()
    result = engine.generate(normalized)
    elapsed = time.perf_counter() - t0
    engine.teardown()
    _clear_gpu()

    total_in = sum(result.input_tokens)
    total_out = sum(result.output_tokens)
    return {
        "elapsed": elapsed,
        "num_requests": len(normalized),
        "input_tokens": total_in,
        "output_tokens": total_out,
        "throughput": len(normalized) / elapsed if elapsed > 0 else 0,
        "tokens_per_second": (total_in + total_out) / elapsed if elapsed > 0 else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mooncake + FlexKV 互补性能测试",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default="model_path/DeepSeek-R1-Distill-Qwen-7B",
        help="模型路径",
    )
    parser.add_argument(
        "--dataset",
        default="data/testdata_tiny.json",
        help="数据集路径",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output", type=str, help="输出 JSON 报告")
    parser.add_argument(
        "--flexkv-endpoint",
        type=str,
        default=None,
        help="FlexKV 服务端点（可选，测试 Mooncake+FlexKV 互补）",
    )
    args = parser.parse_args()

    model_path = args.model
    if not Path(model_path).is_absolute():
        model_path = str(_PROJECT_ROOT / model_path)

    if not Path(model_path).exists():
        print(f"❌ 模型路径不存在: {model_path}")
        return 1

    dataset_path = args.dataset
    if not Path(dataset_path).is_absolute():
        dataset_path = str(_PROJECT_ROOT / dataset_path)
    if not Path(dataset_path).exists():
        print(f"❌ 数据集不存在: {dataset_path}")
        return 1

    print("=" * 70)
    print("Mooncake + FlexKV 互补性能测试")
    print("=" * 70)
    print(f"📂 数据集: {dataset_path}")
    print(f"🔧 模型: {model_path}")
    print()

    results = []
    warmup_prefixes = None

    configs = [
        ("baseline", "baseline", {"schedule_policy": "fifo"}),
        ("fusion_infer (FIFO)", "fusion_infer", {"schedule_policy": "fifo", "use_pin_memory_input": True}),
        ("fusion_infer (length_asc)", "fusion_infer", {"schedule_policy": "length_asc", "use_pin_memory_input": True, "use_in_memory_kv_cache": True}),
        ("mooncake (RadixTree)", "mooncake", {}),
        ("mooncake + Paged KV", "mooncake", {"use_paged_kv": True}),
        ("mooncake + prefix_chain", "mooncake", {"schedule_policy": "prefix_chain"}),
    ]

    if args.flexkv_endpoint:
        configs.append((
            "mooncake + FlexKV",
            "mooncake",
            {"flexkv_endpoint": args.flexkv_endpoint},
        ))

    for name, framework, extra in configs:
        print(f"⏳ {name}...")
        try:
            r = run_benchmark(
                model_path=model_path,
                dataset_path=dataset_path,
                framework=framework,
                extra=extra,
                trust_remote_code=args.trust_remote_code,
                warmup_prefixes=warmup_prefixes,
            )
            r["name"] = name
            r["framework"] = framework
            results.append(r)
            print(f"   tok/s={r['tokens_per_second']:.1f}, throughput={r['throughput']:.2f} req/s")
        except Exception as e:
            print(f"   ✗ {e}")
            import traceback
            traceback.print_exc()
            results.append({"name": name, "framework": framework, "error": str(e)})

    base = next((r for r in results if "tokens_per_second" in r), None)
    if not base:
        print("\n❌ 无有效结果")
        return 1

    base_tps = base["tokens_per_second"]
    print()
    print("=" * 70)
    print("性能对比结果")
    print("=" * 70)
    print(f"  基线: {base_tps:.1f} tok/s")
    print()

    for r in results:
        if "error" in r:
            print(f"  {r['name']}: 失败 ({r['error'][:60]}...)")
            continue
        tps = r.get("tokens_per_second", 0)
        delta = (tps - base_tps) / base_tps * 100 if base_tps > 0 else 0
        print(f"  {r['name']}: {tps:.1f} tok/s ({delta:+.1f}%)")

    best = max((r for r in results if "tokens_per_second" in r), key=lambda x: x["tokens_per_second"])
    print()
    print(f"  ✓ 最佳: {best['name']} ({best['tokens_per_second']:.1f} tok/s)")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n📄 报告: {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
