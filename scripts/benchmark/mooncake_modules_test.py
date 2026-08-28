#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Mooncake 风格模块性能测试。

参考 Mooncake 的 KVCache-centric、Prefill/Decode 分离、调度优化：
- schedule_policy: fifo | length_asc | prefix_chain（KV 缓存利用、batch 效率）
- use_pin_memory_input: CPU→GPU 零拷贝风格传输

使用 model_path 与 data/testdata_tiny.json 做 A/B 测试，有改进则保留，无改进则删除。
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


def run_single(
    model_path: str,
    dataset_path: str,
    framework: str,
    extra: dict,
    trust_remote_code: bool = False,
) -> dict:
    """单次运行，返回指标。"""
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
        batch_size=1,
        max_new_tokens=64,
        temperature=0,
        use_compile=extra.get("use_compile", False),
        compile_mode=extra.get("compile_mode", "default"),
        extra=extra,
    )
    engine_cls = get_engine_class(framework)
    engine = engine_cls(config)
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
        "input_tokens": total_in,
        "output_tokens": total_out,
        "throughput": len(normalized) / elapsed if elapsed > 0 else 0,
        "tokens_per_second": (total_in + total_out) / elapsed if elapsed > 0 else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mooncake 风格模块性能测试",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        required=True,
        help="模型路径（如 model_path/DeepSeek-R1-Distill-Qwen-7B）",
    )
    parser.add_argument(
        "--dataset",
        default="data/testdata_tiny.json",
        help="数据集路径",
    )
    parser.add_argument(
        "--framework",
        default="baseline",
        choices=["baseline", "fusion_infer"],
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output", type=str, help="输出 JSON 报告")
    parser.add_argument(
        "--test-compile",
        action="store_true",
        help="测试 reduce-overhead compile（耗时较长）",
    )
    args = parser.parse_args()

    model_path = args.model
    if not Path(model_path).is_absolute():
        model_path = str(_PROJECT_ROOT / model_path)

    if not Path(model_path).exists():
        print(f"❌ 模型路径不存在: {model_path}")
        return 1

    print(f"📂 数据集: {args.dataset}")
    print(f"🔧 模型: {args.model}")
    print(f"🏗 框架: {args.framework}")
    print()

    results = []
    base_extra = {"schedule_policy": "fifo", "use_pin_memory_input": True}

    # 1) 基线
    print("⏳ [1/5] 基线 (fifo + pin_memory)...")
    try:
        r = run_single(
            model_path=model_path,
            dataset_path=args.dataset,
            framework=args.framework,
            extra=dict(base_extra),
            trust_remote_code=args.trust_remote_code,
        )
        r["name"] = "baseline"
        results.append(r)
        print(f"   tok/s={r['tokens_per_second']:.1f}, throughput={r['throughput']:.2f} req/s")
    except Exception as e:
        print(f"   ✗ {e}")
        import traceback
        traceback.print_exc()
        return 1

    # 2) length_asc（Mooncake KV-centric）
    print("⏳ [2/5] +length_asc (Mooncake KV-centric)...")
    try:
        r = run_single(
            model_path=model_path,
            dataset_path=args.dataset,
            framework=args.framework,
            extra={**base_extra, "schedule_policy": "length_asc"},
            trust_remote_code=args.trust_remote_code,
        )
        r["name"] = "length_asc"
        results.append(r)
        print(f"   tok/s={r['tokens_per_second']:.1f}, throughput={r['throughput']:.2f} req/s")
    except Exception as e:
        print(f"   ✗ {e}")
        results.append({"name": "length_asc", "error": str(e)})

    # 3) prefix_chain（SGLang RadixAttention 风格）
    print("⏳ [3/5] +prefix_chain (Mooncake prefix reuse)...")
    try:
        r = run_single(
            model_path=model_path,
            dataset_path=args.dataset,
            framework=args.framework,
            extra={**base_extra, "schedule_policy": "prefix_chain"},
            trust_remote_code=args.trust_remote_code,
        )
        r["name"] = "prefix_chain"
        results.append(r)
        print(f"   tok/s={r['tokens_per_second']:.1f}, throughput={r['throughput']:.2f} req/s")
    except Exception as e:
        print(f"   ✗ {e}")
        results.append({"name": "prefix_chain", "error": str(e)})

    # 4) 无 pin_memory（对比）
    print("⏳ [4/5] -pin_memory (对比)...")
    try:
        r = run_single(
            model_path=model_path,
            dataset_path=args.dataset,
            framework=args.framework,
            extra={**base_extra, "use_pin_memory_input": False},
            trust_remote_code=args.trust_remote_code,
        )
        r["name"] = "no_pin_memory"
        results.append(r)
        print(f"   tok/s={r['tokens_per_second']:.1f}, throughput={r['throughput']:.2f} req/s")
    except Exception as e:
        print(f"   ✗ {e}")
        results.append({"name": "no_pin_memory", "error": str(e)})

    # 5) reduce-overhead compile（可选）
    if args.test_compile:
        print("⏳ [5/5] +reduce_overhead compile (Mooncake decode optimize)...")
        try:
            r = run_single(
                model_path=model_path,
                dataset_path=args.dataset,
                framework=args.framework,
                extra={
                    **base_extra,
                    "use_compile": True,
                    "compile_mode": "reduce-overhead",
                },
                trust_remote_code=args.trust_remote_code,
            )
            r["name"] = "reduce_overhead_compile"
            results.append(r)
            print(f"   tok/s={r['tokens_per_second']:.1f}, throughput={r['throughput']:.2f} req/s")
        except Exception as e:
            print(f"   ✗ {e}")
            results.append({"name": "reduce_overhead_compile", "error": str(e)})
    else:
        print("   [5/5] 跳过 reduce-overhead compile（使用 --test-compile 启用）")

    # 对比与决策
    base = results[0]
    if "tokens_per_second" not in base:
        print("\n❌ 基线运行失败")
        return 1

    base_tps = base["tokens_per_second"]
    print()
    print("=" * 70)
    print("Mooncake 模块对比结果")
    print("=" * 70)
    print(f"  基线 (fifo+pin): {base_tps:.1f} tok/s")
    print()

    keep_modules = []
    remove_modules = []
    for r in results[1:]:
        if "error" in r:
            print(f"  {r['name']}: 失败 ({r['error'][:50]}...)")
            continue
        tps = r.get("tokens_per_second", 0)
        delta = (tps - base_tps) / base_tps * 100 if base_tps > 0 else 0
        status = f"{tps:.1f} tok/s ({delta:+.1f}%)"
        print(f"  {r['name']}: {status}")
        if delta > 2:
            keep_modules.append(r["name"])
        elif delta < -2:
            remove_modules.append(r["name"])

    print()
    if keep_modules:
        print("  ✓ 建议保留:", ", ".join(keep_modules))
    if remove_modules:
        print("  ✗ 建议移除:", ", ".join(remove_modules))
    if not keep_modules and not remove_modules:
        print("  → 各模块变化在 ±2% 内，保留无害")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n📄 报告: {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
