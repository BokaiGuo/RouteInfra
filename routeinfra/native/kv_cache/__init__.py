# SPDX-License-Identifier: Apache-2.0
"""
KV 缓存原生实现 - 框架内多级缓存与分布式共享。

提供 KVStoreAdapter 接口：
- RadixTree prefix 匹配
- Block 级 KV 存储
- 多级缓存 GPU→CPU→SSD
- 分布式 Redis 共享（可选）
- get_past_key_values 供 decode-only 注入
"""

from .kv_cache_native import KVCacheNativeAdapter

try:
    from .redis_backend import RedisKVBackend, redis_available
except ImportError:
    RedisKVBackend = None  # type: ignore[misc, assignment]
    def redis_available() -> bool:
        return False

__all__ = ["KVCacheNativeAdapter", "RedisKVBackend", "redis_available"]
