#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
vLLM 风格模块性能测试。

使用 model_path 与 data/testdata_tiny.json：
- 基线（无 pin_memory_input）
- +pin_memory_input（vLLM 风格输入预取）

有改进则保留，无改进则删除。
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
    use_pin_memory: bool,
    framework: str = "baseline",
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

    extra = {"schedule_policy": "fifo"}
    if use_pin_memory:
        extra["use_pin_memory_input"] = True

    config = EngineRunConfig(
        engine=framework,
        model_path=model_path,
        trust_remote_code=trust_remote_code,
        batch_size=1,
        max_new_tokens=64,
        temperature=0,
        use_compile=False,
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
    parser = argparse.ArgumentParser(description="vLLM 风格模块性能测试")
    parser.add_argument("--model", required=True, help="模型路径（如 model_path/DeepSeek-R1-Distill-Qwen-7B）")
    parser.add_argument("--dataset", default="data/testdata_tiny.json")
    parser.add_argument("--framework", default="baseline", choices=["baseline", "fusion_infer"])
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output", type=str, help="输出 JSON 报告")
    args = parser.parse_args()

    model_path = args.model
    if not Path(model_path).is_absolute():
        model_path = str(_PROJECT_ROOT / model_path)

    if not Path(model_path).exists():
        print(f"❌ 模型路径不存在: {model_path}")
        return 1

    print(f"📂 数据集: {args.dataset}")
    print(f"🔧 模型: {args.model}")
    print()

    results = []
    # 1) 基线
    print("⏳ [1/2] 基线（无 pin_memory_input）...")
    try:
        r = run_single(
            model_path=model_path,
            dataset_path=args.dataset,
            use_pin_memory=False,
            framework=args.framework,
            trust_remote_code=args.trust_remote_code,
        )
        r["name"] = "baseline"
        results.append(r)
        print(f"   tok/s={r['tokens_per_second']:.1f}, throughput={r['throughput']:.2f} req/s")
    except Exception as e:
        print(f"   ✗ {e}")
        return 1

    # 2) +pin_memory_input
    print("⏳ [2/2] +pin_memory_input (vLLM 风格)...")
    try:
        r = run_single(
            model_path=model_path,
            dataset_path=args.dataset,
            use_pin_memory=True,
            framework=args.framework,
            trust_remote_code=args.trust_remote_code,
        )
        r["name"] = "pin_memory_input"
        results.append(r)
        print(f"   tok/s={r['tokens_per_second']:.1f}, throughput={r['throughput']:.2f} req/s")
    except Exception as e:
        print(f"   ✗ {e}")
        results.append({"name": "pin_memory_input", "error": str(e)})

    # 对比
    base = results[0]
    if "tokens_per_second" in base and "tokens_per_second" in results[1]:
        base_tps = base["tokens_per_second"]
        new_tps = results[1]["tokens_per_second"]
        delta = (new_tps - base_tps) / base_tps * 100 if base_tps > 0 else 0
        print()
        print("=" * 60)
        print("对比结果")
        print("=" * 60)
        print(f"  基线 tok/s:     {base_tps:.1f}")
        print(f"  +pin_memory:    {new_tps:.1f}  ({delta:+.1f}%)")
        if delta > 2:
            print("  → 有改进，保留 pin_memory_input 模块")
        elif delta < -2:
            print("  → 有退化，删除 pin_memory_input 模块")
        else:
            print("  → 变化不大（±2%），保留（无害）")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n📄 报告: {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
