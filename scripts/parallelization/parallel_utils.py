#!/usr/bin/env python3
"""
并行化公共工具模块

提供：
- 并行配置构造（张量/流水线/数据/混合）
- 基于 Transformers 的通用推理循环（baseline / batch）
"""

from typing import Dict, List, Tuple, Any, Optional
import time
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase
from tqdm import tqdm

# 为了与 inference/common_utils 风格统一，统计由外部完成；
# 这里仅返回 input_num_tokens / output_num_tokens 以便复用。


# ===== 并行配置构造 =====

def create_tensor_parallel_config(tensor_parallel_size: int) -> Dict[str, Any]:
    """创建张量并行配置（示例版）。
    说明：Transformers 并不支持自定义字符串键的 device_map，生产建议使用 'auto'/'balanced' + max_memory。
    这里保留 device_map 仅供演示/实验用途。
    """
    device_count = torch.cuda.device_count()
    if tensor_parallel_size > device_count:
        tensor_parallel_size = device_count
    device_map = {}
    for i in range(tensor_parallel_size):
        device_map[f"gpu_{i}"] = i
    max_memory = {i: "8GB" for i in range(tensor_parallel_size)}
    return {
        "tensor_parallel_size": tensor_parallel_size,
        "device_map": device_map if tensor_parallel_size > 1 else "auto",
        "max_memory": max_memory if tensor_parallel_size > 1 else None,
    }


def create_pipeline_parallel_config(pipeline_parallel_size: int) -> Dict[str, Any]:
    """创建流水线并行配置（示例版，同上说明）。"""
    device_count = torch.cuda.device_count()
    if pipeline_parallel_size > device_count:
        pipeline_parallel_size = device_count
    device_map = {}
    for i in range(pipeline_parallel_size):
        device_map[f"stage_{i}"] = i
    max_memory = {i: "8GB" for i in range(pipeline_parallel_size)}
    return {
        "pipeline_parallel_size": pipeline_parallel_size,
        "device_map": device_map if pipeline_parallel_size > 1 else "auto",
        "max_memory": max_memory if pipeline_parallel_size > 1 else None,
    }


def create_data_parallel_config(data_parallel_size: int) -> Dict[str, Any]:
    """创建数据并行配置（示例版）。"""
    device_count = torch.cuda.device_count()
    if data_parallel_size > device_count:
        data_parallel_size = device_count
    return {
        "data_parallel_size": data_parallel_size,
        "device_map": "auto",
        "max_memory": {i: "10GB" for i in range(data_parallel_size)} if data_parallel_size > 0 else None,
    }


def create_hybrid_parallel_config(tensor_parallel_size: int, pipeline_parallel_size: int) -> Dict[str, Any]:
    """创建混合并行配置（示例版）。"""
    device_count = torch.cuda.device_count()
    total_needed = tensor_parallel_size * pipeline_parallel_size
    if total_needed > device_count:
        # 简单回退
        tensor_parallel_size = max(1, min(tensor_parallel_size, device_count))
        pipeline_parallel_size = max(
            1, min(pipeline_parallel_size, device_count // tensor_parallel_size))
        total_needed = tensor_parallel_size * pipeline_parallel_size
    device_map: Dict[str, int] = {}
    gpu_id = 0
    for stage in range(pipeline_parallel_size):
        for tp in range(tensor_parallel_size):
            if gpu_id < device_count:
                device_map[f"stage_{stage}_tensor_{tp}"] = gpu_id
                gpu_id += 1
    max_memory = {i: "8GB" for i in range(min(total_needed, device_count))}
    return {
        "tensor_parallel_size": tensor_parallel_size,
        "pipeline_parallel_size": pipeline_parallel_size,
        "device_map": device_map if total_needed > 1 else "auto",
        "max_memory": max_memory if total_needed > 1 else None,
    }


# ===== 通用推理循环 =====

def run_hf_baseline(
    requests: List[Tuple[str, int, int]],
    model: AutoModelForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
) -> Tuple[float, List[int], List[int]]:
    """逐条请求推理。返回 (elapsed, input_tokens, output_tokens)。"""
    input_num_tokens: List[int] = []
    output_num_tokens: List[int] = []
    start = time.perf_counter()
    for i in tqdm(range(len(requests)), desc="HF Baseline"):
        prompt, _, output_len = requests[i]
        input_ids = tokenizer(prompt, return_tensors="pt",
                              padding=True).input_ids
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids.cuda() if torch.cuda.is_available() else input_ids,
                do_sample=False,
                num_return_sequences=1,
                num_beams=1,
                temperature=1.0,
                top_p=1.0,
                use_cache=True,
                max_new_tokens=output_len,
                pad_token_id=tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id,
            )
        # 仅统计 token 数，不返回文本
        input_num_tokens.append(len(input_ids[0]))
        output_num_tokens.append(len(outputs[0]))
    elapsed = time.perf_counter() - start
    return elapsed, input_num_tokens, output_num_tokens


def run_hf_batch(
    requests: List[Tuple[str, int, int]],
    model: AutoModelForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    batch_size: int = 4,
) -> Tuple[float, List[int], List[int]]:
    """批量推理。返回 (elapsed, input_tokens, output_tokens)。"""
    input_num_tokens: List[int] = []
    output_num_tokens: List[int] = []
    start = time.perf_counter()
    for i in tqdm(range(0, len(requests), batch_size), desc="HF Batch"):
        batch = requests[i: i + batch_size]
        prompts = [req[0] for req in batch]
        max_output_len = max(req[2] for req in batch)
        inputs = tokenizer(prompts, return_tensors="pt", padding=True)
        input_ids = inputs.input_ids
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids.cuda() if torch.cuda.is_available() else input_ids,
                do_sample=False,
                num_return_sequences=1,
                num_beams=1,
                temperature=1.0,
                top_p=1.0,
                use_cache=True,
                max_new_tokens=max_output_len,
                pad_token_id=tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id,
            )
        for j, output in enumerate(outputs):
            input_num_tokens.append(len(input_ids[j]))
            output_num_tokens.append(len(output))
    elapsed = time.perf_counter() - start
    return elapsed, input_num_tokens, output_num_tokens
