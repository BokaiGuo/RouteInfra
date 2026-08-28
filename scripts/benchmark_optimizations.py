# SPDX-License-Identifier: Apache-2.0
"""
性能测试（整合后的 FusionInfer 单一最优配置）。

所有优化已整合：length_asc + InMemory KV + prefetch + parallel tokenize。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="模型路径，如 model_path/DeepSeek-R1-Distill-Qwen-7B")
    parser.add_argument("--dataset", default="data/testdata_tiny.json")
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2, help="batch_size>1 时 async_prefetch 才生效")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output", type=str, help="输出 JSON 报告")
    args = parser.parse_args()

    # 单一最优配置
    extra = {
        "schedule_policy": "length_asc",
        "use_in_memory_kv_cache": True,
        "tokenize_max_workers": 2,
        "prefetch_min_tokens": 32,
    }
    from routeinfra.core.data import InferenceRequest, prepare_requests
    from routeinfra.core.engines import get_engine_class
    from routeinfra.core.engines.base import EngineRunConfig
    path = Path(args.dataset)
    if not path.is_absolute():
        path = Path(_PROJECT_ROOT) / path
    requests = prepare_requests(dataset_path=str(path), num_samples=args.num_samples)
    normalized = [InferenceRequest(prompt=r.prompt, input_len=r.input_len, output_len=r.output_len) for r in requests]
    prompts = [r.prompt for r in requests]
    shared = prompts[0]
    for p in prompts[1:]:
        while not p.startswith(shared) and shared:
            shared = shared[:-1]
    warmup_prefixes = [shared.strip()] if len(shared.strip()) >= 20 else None
    config = EngineRunConfig(
        engine="fusion_infer",
        model_path=args.model,
        trust_remote_code=args.trust_remote_code,
        batch_size=args.batch_size,
        max_new_tokens=128,
        temperature=0.0,
        extra=extra,
    )
    engine_cls = get_engine_class("fusion_infer")
    engine = engine_cls(config)
    engine.setup()
    if warmup_prefixes and hasattr(engine, "warmup_kv_cache"):
        engine.warmup_kv_cache(warmup_prefixes)
    import time
    t0 = time.perf_counter()
    result = engine.generate(normalized)
    elapsed = time.perf_counter() - t0
    engine.teardown()
    total = sum(result.input_tokens) + sum(result.output_tokens)
    tok_s = total / elapsed if elapsed > 0 else 0
    throughput = len(normalized) / elapsed if elapsed > 0 else 0
    print(f"\nFusionInfer（整合优化）: tok/s={tok_s:.1f}, 吞吐={throughput:.2f} req/s")
    results = [{"tokens_per_second": tok_s, "throughput": throughput, "elapsed": elapsed}]
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"报告已保存: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
