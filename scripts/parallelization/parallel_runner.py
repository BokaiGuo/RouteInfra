#!/usr/bin/env python3
"""
支持多种并行策略的推理脚本
- PD分离 (Pipeline Parallelism + Data Parallelism)
- 张量并行 (Tensor Parallelism)
- 流水线并行 (Pipeline Parallelism)
- 数据并行 (Data Parallelism)
"""

from scripts.parallelization.parallel_utils import (
    create_tensor_parallel_config,
    create_pipeline_parallel_config,
    create_data_parallel_config,
    create_hybrid_parallel_config,
    run_hf_baseline,
    run_hf_batch,
)
from scripts.inference.common_utils import (
    load_requests,
    print_inference_stats,
    add_common_args,
    validate_common_args,
    count_tokens,
)
import argparse
import os
import time
import torch
import torch.distributed as dist
from typing import List, Tuple, Dict, Any
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase
from tqdm import tqdm

# 添加项目根目录到路径，便于导入公共工具
project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '../..'))
if project_root not in os.sys.path:
    os.sys.path.insert(0, project_root)

# 导入公共工具


class ParallelInferenceRunner:
    """支持多种并行策略的推理运行器"""

    def __init__(self, model_path: str, tokenizer_path: str = None, trust_remote_code: bool = True):
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path or model_path
        self.trust_remote_code = trust_remote_code
        self.tokenizer = None
        self.model = None

    def load_tokenizer(self):
        """加载tokenizer"""
        print("加载tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_path,
            trust_remote_code=self.trust_remote_code
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        print(f"Tokenizer加载完成: {self.tokenizer.__class__.__name__}")

    def load_model_baseline(self, device_map: str = "auto"):
        """使用baseline.py的方式加载模型（含 FlashAttention-2 支持）"""
        print("使用baseline.py方式加载模型...")
        from routeinfra.core.optimization import resolve_attn_implementation
        attn_impl = resolve_attn_implementation("auto", "cuda")
        load_kw = {
            "torch_dtype": torch.float16,
            "trust_remote_code": self.trust_remote_code,
            "device_map": device_map,
        }
        if attn_impl:
            load_kw["attn_implementation"] = attn_impl
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, **load_kw
            )
        except TypeError:
            load_kw.pop("attn_implementation", None)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, **load_kw
            )
        if hasattr(self.model.config, 'model_type') and self.model.config.model_type == "llama":
            self.tokenizer.pad_token = self.tokenizer.eos_token
        print(f"模型加载完成: {self.model.__class__.__name__}")

    def load_model_tensor_parallel(self, tensor_parallel_size: int = 1):
        """加载支持张量并行的模型"""
        print(f"加载张量并行模型 (tensor_parallel_size={tensor_parallel_size})...")

        # 使用device_map进行张量并行
        if tensor_parallel_size > 1:
            device_map = self._create_tensor_parallel_device_map(
                tensor_parallel_size)
        else:
            device_map = "auto"

        from routeinfra.core.optimization import resolve_attn_implementation
        attn_impl = resolve_attn_implementation("auto", "cuda")
        load_kw = {
            "torch_dtype": torch.float16,
            "trust_remote_code": self.trust_remote_code,
            "device_map": device_map,
            "low_cpu_mem_usage": True,
        }
        if attn_impl:
            load_kw["attn_implementation"] = attn_impl
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, **load_kw
            )
        except TypeError:
            load_kw.pop("attn_implementation", None)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, **load_kw
            )
        print(f"张量并行模型加载完成")

    def load_model_pipeline_parallel(self, pipeline_parallel_size: int = 1):
        """加载支持流水线并行的模型"""
        print(
            f"加载流水线并行模型 (pipeline_parallel_size={pipeline_parallel_size})...")

        # 使用device_map进行流水线并行
        if pipeline_parallel_size > 1:
            device_map = self._create_pipeline_parallel_device_map(
                pipeline_parallel_size)
        else:
            device_map = "auto"

        from routeinfra.core.optimization import resolve_attn_implementation
        attn_impl = resolve_attn_implementation("auto", "cuda")
        load_kw = {
            "torch_dtype": torch.float16,
            "trust_remote_code": self.trust_remote_code,
            "device_map": device_map,
            "low_cpu_mem_usage": True,
        }
        if attn_impl:
            load_kw["attn_implementation"] = attn_impl
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, **load_kw
            )
        except TypeError:
            load_kw.pop("attn_implementation", None)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, **load_kw
            )
        print(f"流水线并行模型加载完成")

    def _create_tensor_parallel_device_map(self, tensor_parallel_size: int) -> Dict[str, int]:
        """创建张量并行的device_map"""
        # 简化版本：将模型层分配到不同GPU
        device_map = {}
        if torch.cuda.device_count() >= tensor_parallel_size:
            for i in range(tensor_parallel_size):
                device_map[f"gpu_{i}"] = i
        return device_map

    def _create_pipeline_parallel_device_map(self, pipeline_parallel_size: int) -> Dict[str, int]:
        """创建流水线并行的device_map"""
        # 简化版本：将模型的不同部分分配到不同GPU
        device_map = {}
        if torch.cuda.device_count() >= pipeline_parallel_size:
            for i in range(pipeline_parallel_size):
                device_map[f"pipeline_stage_{i}"] = i
        return device_map

    def run_baseline_inference(self, requests: List[Tuple[str, int, int]]) -> Tuple[float, List[int], List[int]]:
        """运行baseline推理（单GPU）"""
        print("运行baseline推理...")

        input_num_tokens = []
        output_num_tokens = []
        start = time.perf_counter()

        for i in tqdm(range(len(requests)), desc="Baseline推理"):
            prompt, prompt_len, output_len = requests[i]

            # 生成序列
            input_ids = self.tokenizer(
                prompt, return_tensors="pt", padding=True).input_ids
            llm_outputs = self.model.generate(
                input_ids=input_ids.cuda() if torch.cuda.is_available() else input_ids,
                do_sample=False,
                num_return_sequences=1,
                num_beams=1,
                temperature=1.0,
                top_p=1.0,
                use_cache=True,
                max_new_tokens=output_len,
            )

            # 解码
            self.tokenizer.decode(llm_outputs[0], skip_special_tokens=True)

            input_num_tokens.append(len(input_ids[0]))
            output_num_tokens.append(len(llm_outputs[0]))

        end = time.perf_counter()
        return end - start, input_num_tokens, output_num_tokens

    def run_batch_inference(self, requests: List[Tuple[str, int, int]], batch_size: int = 4) -> Tuple[float, List[int], List[int]]:
        """运行批量推理"""
        print(f"运行批量推理 (batch_size={batch_size})...")

        input_num_tokens = []
        output_num_tokens = []
        start = time.perf_counter()

        for i in tqdm(range(0, len(requests), batch_size), desc="批量推理"):
            batch = requests[i:i + batch_size]
            prompts = [req[0] for req in batch]
            max_output_len = max(req[2] for req in batch)

            # 批量tokenize
            inputs = self.tokenizer(prompts, return_tensors="pt", padding=True)
            input_ids = inputs.input_ids

            # 批量生成
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=input_ids.cuda() if torch.cuda.is_available() else input_ids,
                    do_sample=False,
                    num_return_sequences=1,
                    num_beams=1,
                    temperature=1.0,
                    top_p=1.0,
                    use_cache=True,
                    max_new_tokens=max_output_len,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            # 批量解码
            for j, output in enumerate(outputs):
                self.tokenizer.decode(output, skip_special_tokens=True)
                input_num_tokens.append(len(input_ids[j]))
                output_num_tokens.append(len(output))

        end = time.perf_counter()
        return end - start, input_num_tokens, output_num_tokens

    def run_fusion_infer_inference(self, requests: List[Tuple[str, int, int]]) -> Tuple[float, List[int], List[int]]:
        """使用 FusionInfer 进行推理"""
        print("使用 FusionInfer 进行推理...")
        from routeinfra.fusion_infer.engine import FusionEngine, FusionEngineConfig

        config = FusionEngineConfig(
            model_id="default",
            device="cuda" if torch.cuda.is_available() else "cpu",
            trust_remote_code=True,
            dtype="float16",
        )
        engine = FusionEngine(
            config=config,
            tokenizer=self.tokenizer,
            model=self.model,
            kvstore=None,
        )
        sampling = {"max_tokens": 128, "temperature": 0, "top_p": 1.0}

        input_tokens: List[int] = []
        output_tokens: List[int] = []
        start = time.perf_counter()
        for prompt, _, out_len in requests:
            sampling["max_tokens"] = out_len
            result = engine.generate(prompt, sampling, scope="default")
            input_tokens.append(result.prompt_tokens)
            output_tokens.append(result.completion_tokens)
        elapsed_time = time.perf_counter() - start

        return elapsed_time, input_tokens, output_tokens


def main():
    parser = argparse.ArgumentParser(description="多种并行策略推理测试")
    # 统一通用参数
    add_common_args(parser)
    parser.add_argument("--tokenizer", type=str,
                        default=None, help="tokenizer路径")
    parser.add_argument("--method", type=str, default="all",
                        choices=["baseline", "batch", "fusion_infer",
                                 "tensor_parallel", "pipeline_parallel", "all"],
                        help="推理方法")
    parser.add_argument("--tensor-parallel-size",
                        type=int, default=1, help="张量并行大小")
    parser.add_argument("--pipeline-parallel-size",
                        type=int, default=1, help="流水线并行大小")
    parser.add_argument("--batch-size", type=int, default=4, help="批量大小")

    args = parser.parse_args()
    validate_common_args(args)

    # 加载数据
    requests = load_requests(
        args.dataset,
        args.input_len,
        args.output_len,
        args.num_samples,
        args.seed
    )

    print(f"加载了 {len(requests)} 个请求")

    # 创建推理运行器
    runner = ParallelInferenceRunner(
        model_path=args.model,
        tokenizer_path=args.tokenizer,
        trust_remote_code=args.trust_remote_code
    )

    # 加载tokenizer
    runner.load_tokenizer()

    # 运行不同的推理方法
    if args.method in ["baseline", "all"]:
        print("\n" + "="*50)
        print("测试 Baseline 推理")
        print("="*50)

        runner.load_model_baseline()
        elapsed_time, input_tokens, output_tokens = runner.run_baseline_inference(
            requests)
        print_inference_stats(elapsed_time, requests,
                              input_tokens, output_tokens, "Baseline 推理")

        # 清理内存
        del runner.model
        torch.cuda.empty_cache()

    if args.method in ["batch", "all"]:
        print("\n" + "="*50)
        print("测试 批量推理")
        print("="*50)

        runner.load_model_baseline()
        elapsed_time, input_tokens, output_tokens = runner.run_batch_inference(
            requests, args.batch_size)
        print_inference_stats(elapsed_time, requests,
                              input_tokens, output_tokens, "批量推理")

        # 清理内存
        del runner.model
        torch.cuda.empty_cache()

    if args.method in ["tensor_parallel", "all"] and args.tensor_parallel_size > 1:
        print("\n" + "="*50)
        print(f"测试 张量并行 (size={args.tensor_parallel_size})")
        print("="*50)

        runner.load_model_tensor_parallel(args.tensor_parallel_size)
        elapsed_time, input_tokens, output_tokens = runner.run_baseline_inference(
            requests)
        print_inference_stats(elapsed_time, requests,
                              input_tokens, output_tokens, "张量并行")

        # 清理内存
        del runner.model
        torch.cuda.empty_cache()

    if args.method in ["pipeline_parallel", "all"] and args.pipeline_parallel_size > 1:
        print("\n" + "="*50)
        print(f"测试 流水线并行 (size={args.pipeline_parallel_size})")
        print("="*50)

        runner.load_model_pipeline_parallel(args.pipeline_parallel_size)
        elapsed_time, input_tokens, output_tokens = runner.run_baseline_inference(
            requests)
        print_inference_stats(elapsed_time, requests,
                              input_tokens, output_tokens, "流水线并行")

        # 清理内存
        del runner.model
        torch.cuda.empty_cache()

    if args.method in ["fusion_infer", "all"]:
        print("\n" + "="*50)
        print("测试 FusionInfer 推理")
        print("="*50)

        try:
            runner.load_model_baseline()
            elapsed_time, input_tokens, output_tokens = runner.run_fusion_infer_inference(
                requests)
            print_inference_stats(elapsed_time, requests,
                                  input_tokens, output_tokens, "FusionInfer 推理")
            del runner.model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"FusionInfer 推理失败: {e}")


if __name__ == "__main__":
    main()
