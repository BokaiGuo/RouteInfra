# SPDX-License-Identifier: Apache-2.0
"""
Mooncake 原生模块 - 与远程 KV 互补，追求性能最大化。

远程 KV 负责：分布式 KV 传输、跨节点 prefix 复用（依赖 Mooncake RDMA 引擎）
Mooncake 原生：单机 KV-centric 调度、Prefill/Decode 分离、Paged KV、Prefix 复用

组合使用可实现：单机优化 + 分布式传输 的完整链路。
"""

from .engine import MooncakeNativeEngine

__all__ = ["MooncakeNativeEngine"]
