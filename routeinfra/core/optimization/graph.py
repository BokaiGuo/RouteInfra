# SPDX-License-Identifier: Apache-2.0
"""
计算图优化

支持：
- torch.compile: 图编译优化（PyTorch 2.0+）
- AMP: 自动混合精度
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


@dataclass
class GraphOptimizationConfig:
    """图优化配置。

    支持：torch.compile, CUDA Graph, AMP。
    可选后端：inductor(默认) | onnxruntime | openvino | tvm。
    """

    use_compile: bool = False
    compile_backend: str = "inductor"
    compile_mode: str = "default"  # default | reduce-overhead | max-autotune
    use_amp: bool = True
    amp_dtype: str = "float16"  # float16 | bfloat16
    fullgraph: bool = False  # 严格模式，动态 shape 可能失败
    use_cuda_graph: bool = False  # CUDA Graph 捕获（需静态 shape）


def _get_compile_mode(mode: str) -> str:
    """解析 compile mode。"""
    if mode in ("default", "reduce-overhead", "max-autotune"):
        return mode
    return "default"


def optimize_model(
    model: torch.nn.Module,
    config: Optional[GraphOptimizationConfig] = None,
    **kwargs: Any,
) -> torch.nn.Module:
    """
    对模型应用计算图优化。

    Args:
        model: PyTorch 模型
        config: 优化配置，None 则使用默认
        **kwargs: 覆盖 config 的字段

    Returns:
        优化后的模型（可能为 compile 包装）
    """
    if config is None:
        config = GraphOptimizationConfig()
    for k, v in kwargs.items():
        if hasattr(config, k):
            setattr(config, k, v)

    if config.use_compile and hasattr(torch, "compile"):
        # 优先使用 inductor，reduce-overhead 对 decode 友好
        mode = _get_compile_mode(config.compile_mode)
        backend = config.compile_backend
        if backend not in ("inductor", "cudagraphs", "aot_ts_nvfuser"):
            backend = "inductor"
        try:
            model = torch.compile(
                model,
                mode=mode,
                fullgraph=config.fullgraph,
                backend=backend,
            )
        except Exception as e:
            logger.warning("torch.compile 失败，回退到 eager: %s", e)

    return model


def maybe_cuda_graph_capture(
    model: torch.nn.Module,
    enabled: bool = False,
    warmup_steps: int = 3,
) -> torch.nn.Module:
    """
    可选 CUDA Graph 捕获。decode 阶段 shape 固定时可加速。
    当前为占位，完整实现需配合静态 batch/seq_len。
    """
    if not enabled or not torch.cuda.is_available():
        return model
    # CUDA Graph 需在静态 shape 下 capture，generate 内部动态，此处暂不实现
    return model


def resolve_attn_implementation(
    value: str,
    device: str = "cuda",
) -> Optional[str]:
    """
    解析注意力实现：auto 时在 CUDA 优先 flash_attention_2，否则 sdpa。
    返回 None 表示使用模型默认，否则返回 sdpa | flash_attention_2 | eager。
    """
    try:
        from routeinfra.native.attention import resolve_flash_attention
        return resolve_flash_attention(value, device)
    except ImportError:
        pass
    if value == "auto":
        if device == "cuda" and torch.cuda.is_available():
            return "sdpa"
        return None
    if value in ("sdpa", "flash_attention_2", "eager"):
        return value
    return "sdpa"  # 默认优化


def get_amp_context(use_amp: bool = True, dtype: str = "float16"):
    """获取 AMP 上下文管理器。"""
    from contextlib import nullcontext
    if not use_amp or not torch.cuda.is_available():
        return nullcontext()
    dt = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    return torch.amp.autocast("cuda", dtype=dt)


def apply_graph_optimizations(
    model: torch.nn.Module,
    use_compile: bool = False,
    use_amp: bool = True,
    compile_backend: str = "inductor",
    compile_mode: str = "default",
    fullgraph: bool = False,
) -> torch.nn.Module:
    """
    便捷接口：对模型应用图优化。

    Args:
        model: 模型
        use_compile: 是否使用 torch.compile
        use_amp: 是否使用 AMP（由调用方在 inference 时用 get_amp_context）
        compile_backend: 编译后端
        compile_mode: 编译模式
        fullgraph: 是否严格全图

    Returns:
        优化后的模型
    """
    config = GraphOptimizationConfig(
        use_compile=use_compile,
        compile_backend=compile_backend,
        compile_mode=compile_mode,
        use_amp=use_amp,
        fullgraph=fullgraph,
    )
    return optimize_model(model, config)
