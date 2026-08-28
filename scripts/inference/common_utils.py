#!/usr/bin/env python3
"""
推理脚本公共工具模块

提供所有推理脚本共享的通用功能，避免代码重复。
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from routeinfra.core import data as core_data
from routeinfra.core import metrics as core_metrics


def build_requests_from_dataset(
    dataset_path: str,
    num_samples: Optional[int] = None
) -> List[Tuple[str, int, int]]:
    """
    从 JSON 数据集文件构建请求列表

    Args:
        dataset_path: 数据集文件路径
        num_samples: 限制的样本数量（None 表示使用全部）

    Returns:
        请求列表，每个请求为 (prompt, prompt_len, output_len) 元组
    """
    core_requests = core_data.load_requests_from_file(
        Path(dataset_path), num_samples=num_samples
    )
    return _legacy_request_view(core_requests)


def build_synthetic_requests(
    input_len: int,
    output_len: int,
    num_samples: int,
    prompt_template: str = "hi"
) -> List[Tuple[str, int, int]]:
    """
    构建合成请求列表

    Args:
        input_len: 输入提示长度
        output_len: 输出长度
        num_samples: 样本数量
        prompt_template: 提示模板（默认: "hi"）

    Returns:
        请求列表，每个请求为 (prompt, prompt_len, output_len) 元组
    """
    core_requests = core_data.build_synthetic_requests(
        num_samples=num_samples,
        input_len=input_len,
        output_len=output_len,
        prompt_template=prompt_template,
    )
    return _legacy_request_view(core_requests)


def load_requests(
    dataset_path: Optional[str] = None,
    input_len: Optional[int] = None,
    output_len: Optional[int] = None,
    num_samples: Optional[int] = None,
    seed: int = 0
) -> List[Tuple[str, int, int]]:
    """
    加载请求（从数据集或生成合成数据）

    Args:
        dataset_path: 数据集文件路径（None 表示使用合成数据）
        input_len: 输入提示长度（用于合成数据）
        output_len: 输出长度（用于合成数据）
        num_samples: 样本数量
        seed: 随机种子

    Returns:
        请求列表
    """
    requests = core_data.prepare_requests(
        dataset_path=dataset_path,
        input_len=input_len,
        output_len=output_len,
        num_samples=num_samples,
        seed=seed,
    )
    return _legacy_request_view(requests)


def print_inference_stats(
    elapsed_time: float,
    requests: List[Tuple[str, int, int]],
    input_num_tokens: List[int],
    output_num_tokens: List[int],
    title: str = "推理结果",
    **kwargs
):
    """
    打印推理统计信息

    Args:
        elapsed_time: 耗时（秒）
        requests: 请求列表
        input_num_tokens: 输入 token 数列表
        output_num_tokens: 输出 token 数列表
        title: 标题
            **kwargs: 其他参数（保留兼容）
    """
    num_requests = len(requests)
    prompt_num_tokens = sum(input_num_tokens)
    total_num_tokens = sum(output_num_tokens)
    metrics = core_metrics.PerformanceMetrics(
        name=title,
        elapsed_time=elapsed_time,
        num_requests=num_requests,
        input_tokens=prompt_num_tokens,
        output_tokens=total_num_tokens,
        metadata={"source": "common_utils"},
    )
    core_metrics.print_performance_summary(metrics, title=title)



def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """
    添加通用命令行参数到 ArgumentParser

    Args:
        parser: ArgumentParser 实例

    Returns:
        修改后的 ArgumentParser
    """
    # 基本参数
    parser.add_argument("--dataset", type=str,
                        default=None, help="数据集 JSON 文件路径")
    parser.add_argument("--model", type=str, required=True, help="模型路径")
    parser.add_argument("--tokenizer", type=str,
                        default=None, help="Tokenizer 路径（默认与模型相同）")
    parser.add_argument("--trust-remote-code",
                        action="store_true", help="信任远程代码")

    # 数据参数
    parser.add_argument("--input-len", type=int,
                        default=None, help="输入提示长度（用于合成数据）")
    parser.add_argument("--output-len", type=int,
                        default=None, help="输出长度（用于合成数据）")
    parser.add_argument("--num-samples", type=int,
                        default=None, help="使用的样本数量")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")

    # 推理参数
    parser.add_argument("--batch-size", type=int, default=1, help="批次大小")
    parser.add_argument("--max-new-tokens", type=int,
                        default=128, help="最大新 token 数")
    parser.add_argument("--temperature", type=float, default=0.7, help="温度参数")
    parser.add_argument("--top-p", type=float, default=0.9, help="top-p 参数")

    return parser


def add_memory_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """
    添加内存相关命令行参数

    Args:
        parser: ArgumentParser 实例

    Returns:
        修改后的 ArgumentParser
    """
    parser.add_argument("--gpu-memory-utilization",
                        type=float, default=0.8, help="GPU 内存利用率")
    parser.add_argument("--max-model-len", type=int,
                        default=2048, help="最大模型长度")
    parser.add_argument("--swap-space", type=int, default=2, help="交换空间 (GB)")
    parser.add_argument("--cpu-offload-gb", type=int,
                        default=0, help="CPU 卸载空间 (GB)")

    return parser


def add_dtype_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """
    添加数据类型命令行参数

    Args:
        parser: ArgumentParser 实例

    Returns:
        修改后的 ArgumentParser
    """
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["auto", "half", "float16", "bfloat16", "float", "float32"],
        help="数据类型"
    )

    return parser


def validate_common_args(args: argparse.Namespace) -> None:
    """
    验证通用参数

    Args:
        args: 解析后的参数

    Raises:
        SystemExit: 如果参数无效
    """
    # 设置默认 tokenizer
    if args.tokenizer is None:
        args.tokenizer = args.model

    # 验证数据集和合成数据参数
    if args.dataset is None:
        if args.input_len is None or args.output_len is None:
            raise SystemExit("未提供数据集时，必须指定 --input-len 和 --output-len")
    else:
        if args.input_len is not None or args.output_len is not None:
            raise SystemExit("提供数据集时，不应指定 --input-len 或 --output-len")


def get_tokenizer(tokenizer_path: str, trust_remote_code: bool = False):
    """
    加载 tokenizer

    Args:
        tokenizer_path: Tokenizer 路径
        trust_remote_code: 是否信任远程代码

    Returns:
        Tokenizer 实例，如果失败则返回 None
    """
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(
            tokenizer_path, trust_remote_code=trust_remote_code
        )
    except Exception as e:
        print(f"⚠️  Tokenizer 加载失败: {e}")
        return None


def count_tokens(text: str, tokenizer=None) -> int:
    """
    计算文本的 token 数

    Args:
        text: 文本
        tokenizer: Tokenizer 实例（可选）

    Returns:
        Token 数量
    """
    if tokenizer is not None:
        try:
            input_ids = tokenizer(text, return_tensors="pt").input_ids
            return len(input_ids[0])
        except Exception:
            pass

    # 回退到简单的单词计数
    return len(text.split())


def format_time(seconds: float) -> str:
    """
    格式化时间

    Args:
        seconds: 秒数

    Returns:
        格式化的时间字符串
    """
    return core_metrics.format_duration(seconds)


def format_memory(bytes: float) -> str:
    """
    格式化内存大小

    Args:
        bytes: 字节数

    Returns:
        格式化的内存字符串
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes < 1024.0:
            return f"{bytes:.2f} {unit}"
        bytes /= 1024.0
    return f"{bytes:.2f} PB"


# ===== FlexKV 相关工具函数 =====

def write_flexkv_config(
    config_path: str,
    server_recv_port: str = "ipc:///tmp/flexkv_config",
    enable_cpu: bool = True,
    num_cpu_blocks: int = 16384,
    num_log_interval_requests: int = 200,
    create_if_missing: bool = True
) -> str:
    """
    写入 FlexKV 配置文件

    Args:
        config_path: 配置文件路径
        server_recv_port: 服务器接收端口
        enable_cpu: 是否启用 CPU 缓存
        num_cpu_blocks: CPU block 数量
        num_log_interval_requests: 日志间隔请求数
        create_if_missing: 如果文件不存在则创建

    Returns:
        配置文件绝对路径
    """
    import os

    config_abspath = os.path.abspath(config_path)

    if create_if_missing and not os.path.exists(config_abspath):
        config = {
            "server_recv_port": server_recv_port,
            "cache_config": {
                "enable_cpu": enable_cpu,
                "num_cpu_blocks": num_cpu_blocks
            },
            "num_log_interval_requests": num_log_interval_requests
        }
        with open(config_abspath, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    return config_abspath


def setup_flexkv_environment(
    config_path: str,
    server_recv_port: str = "ipc:///tmp/flexkv_config",
    enable_cpu: bool = True,
    num_cpu_blocks: int = 16384,
    num_log_interval_requests: int = 200
) -> str:
    """
    设置 FlexKV 环境变量

    Args:
        config_path: FlexKV 配置文件路径
        server_recv_port: 服务器接收端口
        enable_cpu: 是否启用 CPU 缓存
        num_cpu_blocks: CPU block 数量
        num_log_interval_requests: 日志间隔请求数

    Returns:
        配置文件绝对路径
    """
    import os

    config_abspath = write_flexkv_config(
        config_path,
        server_recv_port=server_recv_port,
        enable_cpu=enable_cpu,
        num_cpu_blocks=num_cpu_blocks,
        num_log_interval_requests=num_log_interval_requests,
        create_if_missing=True
    )
    os.environ["FLEXKV_CONFIG_PATH"] = config_abspath
    os.environ.setdefault("VLLM_USE_V1", "1")

    return config_abspath


def ensure_fusion_infer_importable() -> None:
    """
    确保 FusionInfer 可以导入

    Raises:
        ImportError: 如果 FusionInfer 不可用
    """
    import sys
    try:
        import routeinfra.fusion_infer  # noqa: F401
    except ImportError as e:
        print("[错误] 未找到 fusion_infer", file=sys.stderr)
        raise ImportError("FusionInfer is not available") from e


def create_flexkv_kv_transfer_config() -> Dict[str, str]:
    """
    创建 FlexKV KV transfer 配置

    Returns:
        KV transfer 配置字典
    """
    return {
        "kv_connector": "FlexKVConnectorV1",
        "kv_role": "kv_both"
    }


def _legacy_request_view(
    requests: List[core_data.InferenceRequest],
) -> List[Tuple[str, int, int]]:
    return [(req.prompt, req.input_len, req.output_len) for req in requests]
