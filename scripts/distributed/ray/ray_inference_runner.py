#!/usr/bin/env python3
"""
Ray 分布式推理运行器
提供命令行接口和高级功能
"""

from scripts.unified.unified_inference_framework import (
    InferenceConfig,
    InferenceFramework,
    ParallelStrategy,
    load_requests
)
from scripts.distributed.ray.ray_inference_engine import RayDistributedInferenceEngine
import argparse
import json
import time
import sys
import os
from typing import List, Tuple, Optional

# 添加项目根目录到路径（必须在导入项目模块之前）
project_root = os.path.abspath(os.path.join(
    os.path.dirname(__file__), '../../..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 导入项目模块（在添加路径之后）


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Ray 分布式推理运行器",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # 数据集参数
    parser.add_argument(
        "--dataset",
        type=str,
        help="数据集文件路径（JSON 格式）"
    )
    parser.add_argument(
        "--input-len",
        type=int,
        help="合成数据的输入长度"
    )
    parser.add_argument(
        "--output-len",
        type=int,
        help="合成数据的输出长度"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="合成数据的样本数量"
    )

    # 模型参数
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="模型路径"
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        help="Tokenizer 路径（默认使用模型路径）"
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="信任远程代码"
    )

    # 框架参数
    parser.add_argument(
        "--framework",
        type=str,
        default="baseline",
        choices=["baseline", "fusion_infer"],
        help="推理框架"
    )
    parser.add_argument(
        "--parallel-strategy",
        type=str,
        default="none",
        choices=["none", "tensor_parallel", "pipeline_parallel",
                 "data_parallel", "pd_separation", "hybrid"],
        help="并行策略"
    )

    # Ray 参数
    parser.add_argument(
        "--num-actors",
        type=int,
        default=1,
        help="Ray Actor 数量（通常等于 GPU 数量）"
    )
    parser.add_argument(
        "--ray-address",
        type=str,
        default=None,
        help="Ray 集群地址（None 表示本地启动）"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="每个 Actor 的批次大小（None 表示自动分配）"
    )

    # 推理参数
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "float32", "bfloat16"],
        help="数据类型"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="最大新 token 数"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="温度参数"
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="top-p 参数"
    )

    # 内存配置
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.8,
        help="GPU 内存利用率"
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=2048,
        help="最大模型长度"
    )

    # 优化配置
    parser.add_argument(
        "--use-compile",
        action="store_true",
        help="使用 torch.compile 优化"
    )
    parser.add_argument(
        "--use-amp",
        action="store_true",
        default=True,
        help="使用自动混合精度"
    )

    # 输出参数
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出结果文件路径"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="详细输出"
    )

    return parser.parse_args()


def create_inference_config(args) -> InferenceConfig:
    """从命令行参数创建推理配置"""
    return InferenceConfig(
        framework=InferenceFramework(args.framework),
        parallel_strategy=ParallelStrategy(args.parallel_strategy),
        model_path=args.model,
        tokenizer_path=args.tokenizer,
        trust_remote_code=args.trust_remote_code,
        dtype=args.dtype,
        batch_size=1,  # Ray 会在 Actor 级别处理批次
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        use_compile=args.use_compile,
        use_amp=args.use_amp
    )


def load_or_generate_requests(args) -> List[Tuple[str, int, int]]:
    """加载或生成推理请求"""
    if args.dataset:
        print(f"📂 从数据集加载请求: {args.dataset}")
        return load_requests(args.dataset)
    elif args.input_len and args.output_len:
        print(f"🔧 生成合成数据: {args.num_samples} 个样本")
        requests = []
        for i in range(args.num_samples):
            prompt = f"这是一个测试提示 {i}。请生成一些内容。"
            requests.append((prompt, args.input_len, args.output_len))
        return requests
    else:
        raise ValueError("必须提供 --dataset 或 --input-len 和 --output-len")


def main():
    """主函数"""
    args = parse_args()

    print("=" * 80)
    print("🚀 Ray 分布式推理运行器")
    print("=" * 80)

    # 创建配置
    config = create_inference_config(args)

    # 加载请求
    requests = load_or_generate_requests(args)
    print(f"📊 总共 {len(requests)} 个推理请求")

    # 创建 Ray 分布式推理引擎
    print(f"\n🔧 配置信息:")
    print(f"   - 框架: {config.framework.value}")
    print(f"   - 并行策略: {config.parallel_strategy.value}")
    print(f"   - Actor 数量: {args.num_actors}")
    print(f"   - 模型路径: {config.model_path}")

    engine = RayDistributedInferenceEngine(
        config=config,
        num_actors=args.num_actors,
        ray_address=args.ray_address
    )

    try:
        # 运行推理
        print(f"\n🚀 开始分布式推理...")
        result = engine.run_inference(requests, batch_size=args.batch_size)

        # 打印结果
        print(f"\n✅ 推理完成!")
        print(f"   - 总耗时: {result.elapsed_time:.2f} 秒")
        print(f"   - 请求数量: {len(requests)}")
        print(f"   - 吞吐量: {len(requests) / result.elapsed_time:.2f} req/s")
        print(f"   - 总输入 tokens: {sum(result.input_tokens)}")
        print(f"   - 总输出 tokens: {sum(result.output_tokens)}")
        if result.output_tokens:
            print(
                f"   - Token 吞吐量: {sum(result.output_tokens) / result.elapsed_time:.2f} tokens/s")

        # 打印内存使用情况
        if result.memory_usage:
            print(f"\n💾 内存使用情况:")
            for key, value in result.memory_usage.items():
                print(f"   - {key}: {value:.2f} GB")

        # 打印 Actor 状态
        if args.verbose:
            print(f"\n📊 Actor 状态:")
            statuses = engine.get_actor_status()
            for status in statuses:
                print(f"   - Actor {status['actor_id']}: "
                      f"初始化={status['initialized']}, "
                      f"GPU={status.get('gpu_id', 'N/A')}")

        # 保存结果
        if args.output:
            output_data = {
                'elapsed_time': result.elapsed_time,
                'num_requests': len(requests),
                'throughput': len(requests) / result.elapsed_time,
                'input_tokens': sum(result.input_tokens),
                'output_tokens': sum(result.output_tokens),
                'token_throughput': sum(result.output_tokens) / result.elapsed_time if result.output_tokens else 0,
                'memory_usage': result.memory_usage,
                # 只保存前5个输出
                'outputs': result.outputs[:5] if args.verbose else []
            }

            os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            print(f"\n💾 结果已保存到: {args.output}")

        # 打印示例输出
        if args.verbose and result.outputs:
            print(f"\n📝 示例输出（前3个）:")
            for i, output in enumerate(result.outputs[:3]):
                print(f"   [{i+1}] {output[:100]}...")

    finally:
        # 清理资源
        engine.cleanup()
        print("\n🧹 清理完成")


if __name__ == "__main__":
    main()
