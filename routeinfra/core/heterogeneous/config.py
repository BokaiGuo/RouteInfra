# SPDX-License-Identifier: Apache-2.0
"""
异构计算配置 - 集中管理 CPU/GPU 重叠相关参数。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class HeterogeneousConfig:
    """
    异构计算配置。

    控制 CPU tokenization、预取深度、传输方式，以最大化 CPU/GPU 重叠。
    """

    tokenize_max_workers: int = 2
    """CPU 多线程 tokenization 的线程数，0/1 退化为单线程。"""

    prefetch_depth: int = 1
    """预取深度：GPU 计算当前 batch 时，CPU 提前准备的 batch 数量。
    1=仅下一批，2=两批 ahead，适合 batch 较小或 tokenize 较慢场景。"""

    use_pin_memory: bool = True
    """CPU 张量在传输前 pin_memory，加速 DMA，仅 CUDA 有效。"""

    use_non_blocking_transfer: bool = True
    """异步 CPU→GPU 传输，与 GPU 计算重叠。"""

    tokenize_chunk_size: Optional[int] = None
    """tokenize 分块大小，None 时自动按 worker 数均分。"""

    def to_extra_dict(self) -> dict:
        """转换为引擎 extra 可用的字典。"""
        return {
            "tokenize_max_workers": self.tokenize_max_workers,
            "heterogeneous_prefetch_depth": self.prefetch_depth,
            "use_pin_memory_input": self.use_pin_memory,
            "use_non_blocking_transfer": self.use_non_blocking_transfer,
        }


def get_default_heterogeneous_config() -> HeterogeneousConfig:
    """返回默认异构计算配置。"""
    return HeterogeneousConfig()
