# SPDX-License-Identifier: Apache-2.0
"""
Redis 分布式后端 - 多节点 KV 共享。

纯 Python 实现，依赖 redis-py（可选）。
- 元数据与 blob 存储于 Redis
- 多节点可读写同一 Redis
- 支持 TTL、namespace
"""

from __future__ import annotations

import hashlib
import pickle
import time
from typing import Any, List, Optional, Tuple

_redis = None


def _get_redis():
    """延迟导入 redis。"""
    global _redis
    if _redis is None:
        try:
            import redis as _redis_mod
            _redis = _redis_mod
        except ImportError:
            _redis = False  # type: ignore
    return _redis if _redis else None


def redis_available() -> bool:
    """是否可用 Redis（已安装 redis-py）。"""
    return _get_redis() is not None


def _hash_tokens(token_ids: List[int]) -> str:
    """对 token 序列做稳定 hash。"""
    data = str(tuple(token_ids)).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:32]


class RedisKVBackend:
    """
    Redis 分布式 KV 后端。

    存储格式：
    - kv_cache:{ns}:blob:{hash} -> pickled past_key_values
    - kv_cache:{ns}:meta:{hash} -> token_len (int, 可选，用于快速校验)
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        namespace: str = "default",
        ttl_seconds: int = 3600,
        password: Optional[str] = None,
        max_blob_size_mb: int = 0,
    ) -> None:
        """
        Args:
            redis_url: Redis 连接 URL
            namespace: 命名空间，避免多租户冲突
            ttl_seconds: blob 过期时间，0=永不过期
            password: Redis 密码（若 URL 中未包含）
            max_blob_size_mb: 单条 blob 最大 MB，0=不限制
        """
        if not redis_available():
            raise ImportError("redis-py 未安装，请执行: pip install redis")
        self.redis_url = redis_url
        self.namespace = namespace or "default"
        self.ttl_seconds = ttl_seconds
        self.password = password
        self.max_blob_size_mb = max_blob_size_mb
        self._client = None

    def _connect(self):
        """建立 Redis 连接。"""
        if self._client is not None:
            return self._client
        r = _get_redis()
        self._client = r.from_url(
            self.redis_url,
            password=self.password,
            decode_responses=False,
        )
        return self._client

    def _key_blob(self, token_ids: List[int]) -> str:
        h = _hash_tokens(token_ids)
        return f"kv_cache:{self.namespace}:blob:{h}"

    def _key_meta(self, token_ids: List[int]) -> str:
        h = _hash_tokens(token_ids)
        return f"kv_cache:{self.namespace}:meta:{h}"

    def put(
        self,
        token_ids: List[int],
        past_key_values: Any,
        node_id: int = 0,
    ) -> bool:
        """写入 Redis。"""
        try:
            client = self._connect()
            key = self._key_blob(token_ids)
            data = pickle.dumps(past_key_values, protocol=pickle.HIGHEST_PROTOCOL)
            if self.max_blob_size_mb > 0 and len(data) > self.max_blob_size_mb * 1024 * 1024:
                return False
            client.set(key, data)
            if self.ttl_seconds > 0:
                client.expire(key, self.ttl_seconds)
            meta_key = self._key_meta(token_ids)
            client.set(meta_key, str(len(token_ids)).encode())
            if self.ttl_seconds > 0:
                client.expire(meta_key, self.ttl_seconds)
            return True
        except Exception:
            return False

    def get(self, token_ids: List[int]) -> Optional[Any]:
        """从 Redis 读取，返回 past_key_values 或 None。"""
        try:
            client = self._connect()
            key = self._key_blob(token_ids)
            data = client.get(key)
            if data is None:
                return None
            return pickle.loads(data)
        except Exception:
            return None

    def exists(self, token_ids: List[int]) -> bool:
        """检查是否存在。"""
        try:
            client = self._connect()
            key = self._key_blob(token_ids)
            return bool(client.exists(key))
        except Exception:
            return False

    def match_longest_prefix(
        self,
        token_ids: List[int],
    ) -> Tuple[int, Optional[Any]]:
        """
        匹配最长已缓存的 prefix。

        Returns:
            (matched_len, past_key_values) 或 (0, None)
        """
        try:
            client = self._connect()
            for k in range(len(token_ids), 0, -1):
                prefix = token_ids[:k]
                key = self._key_blob(prefix)
                data = client.get(key)
                if data is not None:
                    pkv = pickle.loads(data)
                    return k, pkv
            return 0, None
        except Exception:
            return 0, None

    def delete(self, token_ids: List[int]) -> bool:
        """删除指定 prefix。"""
        try:
            client = self._connect()
            client.delete(self._key_blob(token_ids))
            client.delete(self._key_meta(token_ids))
            return True
        except Exception:
            return False

    def close(self) -> None:
        """关闭连接。"""
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
