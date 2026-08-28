#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
与 baseline 的系统对比测试。

在小数据集上依次运行：
1. baseline.py 风格（scripts/inference/baseline 直接 HF）
2. 统一框架 BaselineEngine
3. 统一框架 FusionInferEngine

输出 Elapsed time, Throughput, Tokens/s, Prompt_num_tokens, Total_num_tokens 对比表。
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


@dataclass
class RunResult:
    """单次运行结果。"""
    name: str
    elapsed_time: float
    num_requests: int
    input_tokens: int
    output_tokens: int
    success: bool = True
    error: Optional[str] = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def throughput(self) -> float:
        if self.elapsed_time <= 0:
            return 0.0
        return self.num_requests / self.elapsed_time

    @property
    def tokens_per_second(self) -> float:
        if self.elapsed_time <= 0:
            return 0.0
        return self.total_tokens / self.elapsed_time


def _clear_gpu():
    """释放 GPU 内存。"""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_baseline_script(
    requests: List[Tuple[str, int, int]],
    model_path: str,
    tokenizer_path: Optional[str],
    batch_size: int,
    max_new_tokens: int,
    trust_remote_code: bool,
    dtype: str,
) -> RunResult:
    """运行 scripts/inference/baseline.py 风格的直接 HF 推理。"""
    from scripts.inference.common_utils import get_tokenizer, count_tokens

    tokenizer_path = tokenizer_path or model_path
    tokenizer = get_tokenizer(tokenizer_path, trust_remote_code)
    if tokenizer is None:
        return RunResult(
            name="baseline.py (HF direct)",
            elapsed_time=0,
            num_requests=0,
            input_tokens=0,
            output_tokens=0,
            success=False,
            error="Tokenizer 加载失败",
        )

    import torch
    from routeinfra.core.optimization import resolve_attn_implementation
    from transformers import AutoModelForCausalLM

    attn_impl = resolve_attn_implementation("sdpa", "cuda")
    load_kw = {
        "torch_dtype": getattr(torch, dtype, torch.float16),
        "trust_remote_code": trust_remote_code,
    }
    if attn_impl:
        load_kw["attn_implementation"] = attn_impl
    try:
        llm = AutoModelForCausalLM.from_pretrained(model_path, **load_kw).cuda()
    except TypeError:
        load_kw.pop("attn_implementation", None)
        llm = AutoModelForCausalLM.from_pretrained(model_path, **load_kw).cuda()

    input_num_tokens: List[int] = []
    output_num_tokens: List[int] = []

    start = time.perf_counter()
    for i in range(0, len(requests), batch_size):
        batch = requests[i : i + batch_size]
        prompts = [p for (p, _, _) in batch]
        max_nt = min(max(out_len for (_, _, out_len) in batch), max_new_tokens)
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            generated_ids = llm.generate(
                **inputs,
                do_sample=False,
                use_cache=True,
                max_new_tokens=max_nt,
            )
        generated_text = tokenizer.batch_decode(
            generated_ids[:, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        for prompt, text in zip(prompts, generated_text):
            input_num_tokens.append(count_tokens(prompt, tokenizer))
            output_num_tokens.append(count_tokens(text, tokenizer))
    elapsed = time.perf_counter() - start

    del llm
    _clear_gpu()

    return RunResult(
        name="baseline.py (HF direct)",
        elapsed_time=elapsed,
        num_requests=len(requests),
        input_tokens=sum(input_num_tokens),
        output_tokens=sum(output_num_tokens),
    )


def run_unified_engine(
    requests: List[Tuple[str, int, int]],
    model_path: str,
    tokenizer_path: Optional[str],
    framework: str,
    batch_size: int,
    max_new_tokens: int,
    trust_remote_code: bool,
) -> RunResult:
    """运行统一框架引擎（baseline / fusion_infer）。"""
    from routeinfra.core.data import InferenceRequest
    from routeinfra.core.engines import get_engine_class
    from routeinfra.core.engines.base import EngineRunConfig

    engine_cls = get_engine_class(framework)
    if engine_cls is None:
        return RunResult(
            name=f"Unified ({framework})",
            elapsed_time=0,
            num_requests=0,
            input_tokens=0,
            output_tokens=0,
            success=False,
            error=f"未找到引擎: {framework}",
        )

    config = EngineRunConfig(
        engine=framework,
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        trust_remote_code=trust_remote_code,
        dtype="float16",
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
    )
    engine = engine_cls(config)

    norm = [
        InferenceRequest(prompt=p, input_len=il, output_len=ol)
        for p, il, ol in requests
    ]

    try:
        engine.setup()
        result = engine.generate(norm)
    except Exception as e:
        return RunResult(
            name=f"Unified ({framework})",
            elapsed_time=0,
            num_requests=0,
            input_tokens=0,
            output_tokens=0,
            success=False,
            error=str(e),
        )
    finally:
        engine.teardown()
        _clear_gpu()

    return RunResult(
        name=f"Unified ({framework})",
        elapsed_time=result.elapsed_time,
        num_requests=len(requests),
        input_tokens=sum(result.input_tokens),
        output_tokens=sum(result.output_tokens),
    )


def print_comparison_table(results: List[RunResult]) -> None:
    """打印对比表格。"""
    headers = [
        "Engine",
        "Elapsed(s)",
        "Throughput(req/s)",
        "Tokens/s",
        "Prompt_tokens",
        "Total_tokens",
        "Status",
    ]
    col_widths = [24, 12, 16, 12, 14, 12, 8]
    row_fmt = " | ".join(f"{{:<{w}}}" for w in col_widths)

    print("\n" + "=" * 100)
    print("系统对比测试结果")
    print("=" * 100)
    print(row_fmt.format(*headers))
    print("-" * 100)

    for r in results:
        status = "OK" if r.success else f"FAIL: {r.error or '?'}"
        print(
            row_fmt.format(
                r.name[:23],
                f"{r.elapsed_time:.3f}",
                f"{r.throughput:.2f}",
                f"{r.tokens_per_second:.1f}",
                str(r.input_tokens),
                str(r.total_tokens),
                status[:7],
            )
        )
    print("=" * 100)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="与 baseline 的系统对比测试",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/testdata_tiny.json",
        help="数据集路径（默认小数据集）",
    )
    parser.add_argument("--model", type=str, required=True, help="模型路径")
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--engines",
        type=str,
        nargs="+",
        default=["baseline_script", "unified_baseline", "unified_fusion_infer"],
        help="要测试的引擎: baseline_script, unified_baseline, unified_fusion_infer",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="将结果写入 JSON 文件",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="限制样本数（默认使用全部）",
    )
    args = parser.parse_args()

    dataset_path = args.dataset
    if not dataset_path.startswith("/") and not Path(dataset_path).exists():
        dataset_path = str(_PROJECT_ROOT / dataset_path)
    if not Path(dataset_path).exists():
        print(f"❌ 数据集不存在: {dataset_path}")
        return 1

    from routeinfra.core.data import prepare_requests

    core_reqs = prepare_requests(
        dataset_path=dataset_path,
        num_samples=args.num_samples,
    )
    requests = [(r.prompt, r.input_len, r.output_len) for r in core_reqs]
    print(f"📂 数据集: {dataset_path}, 样本数: {len(requests)}")
    print(f"🔧 模型: {args.model}")
    print()

    results: List[RunResult] = []

    if "baseline_script" in args.engines:
        print("⏳ 运行 baseline.py (HF direct)...")
        r = run_baseline_script(
            requests=requests,
            model_path=args.model,
            tokenizer_path=args.tokenizer,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            trust_remote_code=args.trust_remote_code,
            dtype="float16",
        )
        results.append(r)
        if r.success:
            print(f"   ✓ {r.elapsed_time:.2f}s, {r.throughput:.2f} req/s, {r.tokens_per_second:.1f} tok/s")
        else:
            print(f"   ✗ {r.error}")

    if "unified_baseline" in args.engines:
        print("⏳ 运行 Unified BaselineEngine...")
        r = run_unified_engine(
            requests=requests,
            model_path=args.model,
            tokenizer_path=args.tokenizer,
            framework="baseline",
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            trust_remote_code=args.trust_remote_code,
        )
        results.append(r)
        if r.success:
            print(f"   ✓ {r.elapsed_time:.2f}s, {r.throughput:.2f} req/s, {r.tokens_per_second:.1f} tok/s")
        else:
            print(f"   ✗ {r.error}")

    if "unified_fusion_infer" in args.engines:
        print("⏳ 运行 Unified FusionInferEngine...")
        r = run_unified_engine(
            requests=requests,
            model_path=args.model,
            tokenizer_path=args.tokenizer,
            framework="fusion_infer",
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            trust_remote_code=args.trust_remote_code,
        )
        results.append(r)
        if r.success:
            print(f"   ✓ {r.elapsed_time:.2f}s, {r.throughput:.2f} req/s, {r.tokens_per_second:.1f} tok/s")
        else:
            print(f"   ✗ {r.error}")

    print_comparison_table(results)

    if args.output:
        out_data = [
            {
                "name": r.name,
                "elapsed_time": r.elapsed_time,
                "throughput": r.throughput,
                "tokens_per_second": r.tokens_per_second,
                "prompt_num_tokens": r.input_tokens,
                "total_num_tokens": r.total_tokens,
                "success": r.success,
                "error": r.error,
            }
            for r in results
        ]
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n📄 结果已写入: {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
