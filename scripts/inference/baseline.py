"""Benchmark offline inference throughput."""

# 第一步：设置路径（必须在导入项目模块之前）
import os
import sys
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# 第二步：导入项目模块
from scripts.inference.common_utils import (
    load_requests,
    get_tokenizer,
    print_inference_stats,
    add_common_args,
    add_dtype_args,
    validate_common_args,
    count_tokens,
)
import argparse
import time
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase
from tqdm import tqdm



def run_model(
    requests: List[Tuple[str, int, int]],
    model: str,
    tokenizer: PreTrainedTokenizerBase,
    dtype: str = "float16",
    batch_size: int = 1,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.9,
    trust_remote_code: bool = False,
    attn_implementation: str = "auto",
) -> Tuple[float, List[int], List[int]]:
    """运行模型推理，返回 (elapsed_seconds, input_num_tokens, output_num_tokens)。"""
    torch_dtype = getattr(torch, dtype, torch.float16)
    from routeinfra.core.optimization import resolve_attn_implementation
    attn_impl = resolve_attn_implementation(attn_implementation, "cuda")
    load_kw = {
        "torch_dtype": torch_dtype,
        "trust_remote_code": trust_remote_code,
    }
    if attn_impl:
        load_kw["attn_implementation"] = attn_impl
    try:
        llm = AutoModelForCausalLM.from_pretrained(model, **load_kw).cuda()
    except TypeError:
        load_kw.pop("attn_implementation", None)
        llm = AutoModelForCausalLM.from_pretrained(model, **load_kw).cuda()

    input_num_tokens = []
    output_num_tokens = []

    start = time.perf_counter()

    for i in tqdm(range(0, len(requests), batch_size), desc="处理批次"):
        batch = requests[i: i + batch_size]
        prompts = [p for (p, _, _) in batch]
        max_new_tokens_batch = min(max(out_len for (_, _, out_len) in batch),
                                   max_new_tokens)

        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(
            "cuda")
        generated_ids = llm.generate(
            **inputs,
            do_sample=False,
            use_cache=True,
            max_new_tokens=max_new_tokens_batch,
            temperature=temperature,
            top_p=top_p,
        )
        generated_text = tokenizer.batch_decode(
            generated_ids[:, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True)

        for prompt, text in zip(prompts, generated_text):
            input_num_tokens.append(count_tokens(prompt, tokenizer))
            output_num_tokens.append(count_tokens(text, tokenizer))

    end = time.perf_counter()
    return end - start, input_num_tokens, output_num_tokens


def main():
    parser = argparse.ArgumentParser(description="Benchmark the throughput.")
    add_common_args(parser)
    add_dtype_args(parser)
    args = parser.parse_args()

    validate_common_args(args)

    tokenizer = get_tokenizer(
        args.tokenizer or args.model, args.trust_remote_code)
    if tokenizer:
        print(f"✅ Tokenizer 加载成功: {args.tokenizer or args.model}")

    requests = load_requests(
        args.dataset,
        args.input_len,
        args.output_len,
        args.num_samples,
        args.seed
    )

    print(f"\n准备处理 {len(requests)} 个请求")

    elapsed_time, input_num_tokens, output_num_tokens = run_model(
        requests=requests,
        model=args.model,
        tokenizer=tokenizer,
        dtype=args.dtype,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        trust_remote_code=args.trust_remote_code,
        attn_implementation=getattr(args, "attn_implementation", "auto"),
    )

    print_inference_stats(
        elapsed_time, requests, input_num_tokens, output_num_tokens, "推理结果"
    )


if __name__ == "__main__":
    sys.exit(main())
