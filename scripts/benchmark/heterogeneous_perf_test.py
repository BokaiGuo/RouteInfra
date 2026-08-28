#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
异构计算改进性能测试。

对比：
- fusion_infer (length_asc)：默认，prefetch_depth=1，max_workers=2
- fusion_infer + heterogeneous_prefetch_depth=2：多批预取
- fusion_infer + tokenize_max_workers=1：单线程预取（验证 max_workers 影响）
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
    extra: dict,
    trust_remote_code: bool = False,
) -> dict:
    """单次性能测试。"""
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
        engine="fusion_infer",
        model_path=model_path,
        trust_remote_code=trust_remote_code,
        batch_size=4,
        max_new_tokens=64,
        temperature=0,
        extra=extra,
    )
    engine = get_engine_class("fusion_infer")(config)
    engine.setup()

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
        "tokens_per_second": (total_in + total_out) / elapsed if elapsed > 0 else 0,
        "throughput": len(normalized) / elapsed if elapsed > 0 else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="异构计算性能测试")
    parser.add_argument("--model", default="model_path/DeepSeek-R1-Distill-Qwen-7B")
    parser.add_argument("--dataset", default="data/testdata_tiny.json")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output", type=str)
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

    print("=" * 60)
    print("异构计算改进性能测试")
    print("=" * 60)
    print(f"模型: {model_path}")
    print(f"数据集: {dataset_path}")
    print()

    # 预热：首次 GPU 推理有 CUDA 初始化开销，先跑一次不计时
    print("⏳ 预热 (CUDA warmup)...")
    warmup_extra = {"schedule_policy": "length_asc", "use_pin_memory_input": True, "use_in_memory_kv_cache": True}
    try:
        run_benchmark(model_path, dataset_path, warmup_extra, args.trust_remote_code)
    except Exception:
        pass
    print("   完成\n")

    configs = [
        (
            "fusion_infer (length_asc, max_workers=2, prefetch_depth=1)",
            {"schedule_policy": "length_asc", "use_pin_memory_input": True, "use_in_memory_kv_cache": True, "tokenize_max_workers": 2},
        ),
        (
            "fusion_infer + heterogeneous_prefetch_depth=2",
            {"schedule_policy": "length_asc", "use_pin_memory_input": True, "use_in_memory_kv_cache": True, "tokenize_max_workers": 2, "heterogeneous_prefetch_depth": 2},
        ),
        (
            "fusion_infer + tokenize_max_workers=1 (单线程预取)",
            {"schedule_policy": "length_asc", "use_pin_memory_input": True, "use_in_memory_kv_cache": True, "tokenize_max_workers": 1},
        ),
    ]

    results = []
    for name, extra in configs:
        print(f"⏳ {name}...")
        try:
            r = run_benchmark(model_path, dataset_path, extra, args.trust_remote_code)
            r["name"] = name
            results.append(r)
            print(f"   tok/s={r['tokens_per_second']:.1f}, throughput={r['throughput']:.2f} req/s")
        except Exception as e:
            print(f"   ✗ {e}")
            import traceback
            traceback.print_exc()
            results.append({"name": name, "error": str(e)})

    base = next((r for r in results if "tokens_per_second" in r), None)
    if not base:
        print("\n❌ 无有效结果")
        return 1

    print()
    print("=" * 60)
    print("对比结果")
    print("=" * 60)
    base_tps = base["tokens_per_second"]
    for r in results:
        if "error" in r:
            print(f"  {r['name']}: 失败")
            continue
        tps = r["tokens_per_second"]
        delta = (tps - base_tps) / base_tps * 100 if base_tps > 0 else 0
        print(f"  {r['name']}: {tps:.1f} tok/s ({delta:+.1f}%)")

    best = max((r for r in results if "tokens_per_second" in r), key=lambda x: x["tokens_per_second"])
    print(f"\n✓ 最佳: {best['name']} ({best['tokens_per_second']:.1f} tok/s)")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n报告: {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
