# SPDX-License-Identifier: Apache-2.0
"""
KV 缓存原生适配器 - 框架内多级缓存与分布式共享。

能力：
- 多级缓存：GPU → CPU → SSD
- Block 级 mempool 与 eviction
- 异步 prefetch（CPU/SSD → GPU）
- RadixTree prefix 匹配
- evict_ratio、evict_start_threshold、hit_reward_seconds
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from routeinfra.fusion_infer.kv_controller.base import (
    AsyncHandle,
    BlockSpec,
    KVStoreAdapter,
    MatchPlan,
    WaitPolicy,
    WaitResult,
)
from routeinfra.native.prefix import RadixTreeCache, PrefixMatchResult

from .mempool import BlockMempool

try:
    from .redis_backend import RedisKVBackend, redis_available
except ImportError:
    RedisKVBackend = None  # type: ignore[misc, assignment]
    def redis_available() -> bool:
        return False


def _tokens_to_blocks(token_ids: List[int], block_size: int) -> int:
    return (len(token_ids) + block_size - 1) // block_size


def _move_pkv_to_device(past_key_values: Any, device: str) -> Any:
    """将 past_key_values 移动到目标设备。"""
    if past_key_values is None:
        return None
    try:
        import torch
        out = []
        for layer in past_key_values:
            k, v = layer[0], layer[1]
            if hasattr(k, "to") and hasattr(v, "to"):
                out.append((k.to(device, non_blocking=True), v.to(device, non_blocking=True)))
            else:
                out.append((k, v))
        return tuple(out)
    except Exception:
        return past_key_values


def _move_pkv_to_cpu(past_key_values: Any) -> Any:
    """将 past_key_values 移到 CPU。"""
    return _move_pkv_to_device(past_key_values, "cpu")


@dataclass
class _CacheEntry:
    """单条缓存条目。"""
    past_key_values: Any
    num_blocks: int
    block_ids: List[int] = field(default_factory=list)  # mempool 分配的物理 block_id
    last_access_ts: float = 0.0
    last_hit_ts: float = 0.0


class KVCacheNativeAdapter(KVStoreAdapter):
    """
    KV 缓存原生实现 - 多级缓存与分布式共享。

    特性：
    - 多级缓存：GPU（热）→ CPU（温）→ SSD（冷，可选）
    - Block 级 mempool，evict_ratio / evict_start_threshold
    - 异步 prefetch：CPU/SSD → GPU
    - hit_reward_seconds：频率感知宽限，近期命中免 eviction
    - Redis 分布式共享（可选）
    """

    def __init__(
        self,
        block_size: int = 16,
        max_gpu_blocks: int = 0,
        max_cpu_blocks: int = 0,
        max_ssd_blocks: int = 0,
        evict_ratio: float = 0.1,
        evict_start_threshold: float = 0.9,
        hit_reward_seconds: int = 0,
        ssd_dir: Optional[str] = None,
        device: str = "cuda",
        redis_url: Optional[str] = None,
        redis_namespace: str = "default",
        redis_ttl_seconds: int = 3600,
        redis_password: Optional[str] = None,
        redis_publish_on_populate: bool = True,
        node_id: int = 0,
    ) -> None:
        """
        Args:
            block_size: 每 block 的 token 数（tokens_per_block）
            max_gpu_blocks: GPU 层最大 block 数，0=不限制
            max_cpu_blocks: CPU 层最大 block 数，0=不限制
            max_ssd_blocks: SSD 层最大 block 数，0=禁用
            evict_ratio: 触发 eviction 时最少淘汰比例
            evict_start_threshold: 利用率超过此值时触发 eviction
            hit_reward_seconds: 近期命中的条目宽限秒数，0=不启用
            ssd_dir: SSD 持久化目录，None=禁用 SSD 层
            device: 目标 GPU 设备
            redis_url: Redis 连接 URL，None=禁用分布式
            redis_namespace: Redis 命名空间
            redis_ttl_seconds: Redis blob TTL
            redis_password: Redis 密码
            redis_publish_on_populate: populate 时是否发布到 Redis
            node_id: 节点 ID（多节点时区分）
        """
        if block_size <= 0 or (block_size & (block_size - 1)) != 0:
            raise ValueError(f"block_size 必须为 2 的幂，got {block_size}")
        self.block_size = block_size
        self.max_gpu_blocks = max_gpu_blocks
        self.max_cpu_blocks = max_cpu_blocks
        self.max_ssd_blocks = max_ssd_blocks
        self.evict_ratio = evict_ratio
        self.evict_start_threshold = evict_start_threshold
        self.hit_reward_seconds = hit_reward_seconds
        self.ssd_dir = Path(ssd_dir) if ssd_dir else None
        self.device = device
        self.node_id = node_id

        self._redis: Optional[RedisKVBackend] = None
        if redis_url and redis_available():
            try:
                self._redis = RedisKVBackend(
                    redis_url=redis_url,
                    namespace=redis_namespace,
                    ttl_seconds=redis_ttl_seconds,
                    password=redis_password,
                )
            except Exception:
                self._redis = None
        self._redis_publish_on_populate = redis_publish_on_populate

        self._radix = RadixTreeCache(block_size=block_size)
        self._tier_gpu: OrderedDict[tuple, _CacheEntry] = OrderedDict()
        self._tier_cpu: OrderedDict[tuple, _CacheEntry] = OrderedDict()
        self._tier_ssd: Dict[tuple, str] = {}  # cache_key -> file path
        self._key_to_tier: Dict[tuple, str] = {}  # cache_key -> "gpu"|"cpu"|"ssd"|"redis"

        self._mempool_gpu = BlockMempool(max_gpu_blocks) if max_gpu_blocks > 0 else None
        self._mempool_cpu = BlockMempool(max_cpu_blocks) if max_cpu_blocks > 0 else None

        self._handle_counter = 0
        self._pending_prefetch: Dict[str, Tuple[threading.Event, tuple, str]] = {}
        self._prefetch_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="kv_cache_prefetch")
        self._lock = threading.RLock()

    def _num_blocks(self, token_ids: List[int]) -> int:
        return _tokens_to_blocks(token_ids, self.block_size)

    def _evict_gpu_if_needed(self, num_required: int) -> None:
        """GPU 层 eviction：超限时迁移到 CPU 或丢弃。"""
        if self._mempool_gpu is None:
            return
        free = self._mempool_gpu.num_free_blocks
        used = self._mempool_gpu.num_used_blocks
        total = self._mempool_gpu.num_total_blocks
        utilization = used / total if total > 0 else 0

        need_evict = (
            utilization >= self.evict_start_threshold
            or num_required > free
        )
        if not need_evict:
            return

        now = time.time()
        to_evict: List[tuple] = []
        for key in list(self._tier_gpu.keys()):
            if len(to_evict) >= max(1, int(total * self.evict_ratio)):
                break
            entry = self._tier_gpu[key]
            if self.hit_reward_seconds > 0 and (now - entry.last_hit_ts) < self.hit_reward_seconds:
                continue
            to_evict.append(key)

        for key in to_evict:
            self._evict_one_from_gpu(key)

    def _evict_one_from_gpu(self, key: tuple) -> None:
        """将一条从 GPU 迁出到 CPU（或丢弃）。"""
        with self._lock:
            if key not in self._tier_gpu:
                return
            entry = self._tier_gpu.pop(key)
            self._key_to_tier.pop(key, None)
            if self._mempool_gpu and entry.block_ids:
                self._mempool_gpu.recycle_blocks(entry.block_ids)

            if self.max_cpu_blocks > 0:
                self._evict_cpu_if_needed(entry.num_blocks)
                if self._mempool_cpu and self._mempool_cpu.num_free_blocks >= entry.num_blocks:
                    pkv_cpu = _move_pkv_to_cpu(entry.past_key_values)
                    cpu_block_ids = self._mempool_cpu.try_allocate(entry.num_blocks)
                    if cpu_block_ids is None:
                        self._radix.remove(list(key))
                        return
                    self._tier_cpu[key] = _CacheEntry(
                        past_key_values=pkv_cpu,
                        num_blocks=entry.num_blocks,
                        block_ids=cpu_block_ids,
                        last_access_ts=entry.last_access_ts,
                        last_hit_ts=entry.last_hit_ts,
                    )
                    self._key_to_tier[key] = "cpu"
                else:
                    self._radix.remove(list(key))

    def _evict_cpu_if_needed(self, num_required: int) -> None:
        """CPU 层 eviction。"""
        if self._mempool_cpu is None:
            return
        free = self._mempool_cpu.num_free_blocks
        used = self._mempool_cpu.num_used_blocks
        total = self._mempool_cpu.num_total_blocks
        utilization = used / total if total > 0 else 0
        if utilization < self.evict_start_threshold and num_required <= free:
            return

        now = time.time()
        for key in list(self._tier_cpu.keys()):
            if self._mempool_cpu.num_free_blocks >= num_required:
                break
            entry = self._tier_cpu.get(key)
            if entry and self.hit_reward_seconds > 0 and (now - entry.last_hit_ts) < self.hit_reward_seconds:
                continue
            entry = self._tier_cpu.pop(key, None)
            if entry is None:
                continue
            self._key_to_tier.pop(key, None)
            self._radix.remove(list(key))
            if self._mempool_cpu and getattr(entry, "block_ids", None):
                self._mempool_cpu.recycle_blocks(entry.block_ids)

    def populate(self, token_ids: List[int], past_key_values: Any) -> None:
        """预填充：将 prefix 的 KV 存入 GPU 层。"""
        if not token_ids or past_key_values is None:
            return
        key = tuple(token_ids)
        num_blocks = self._num_blocks(token_ids)

        with self._lock:
            self._evict_gpu_if_needed(num_blocks)

            block_ids: List[int] = []
            if self._mempool_gpu and self.max_gpu_blocks > 0:
                block_ids = self._mempool_gpu.try_allocate(num_blocks) or []
                if len(block_ids) < num_blocks:
                    self._evict_gpu_if_needed(num_blocks)
                    block_ids = self._mempool_gpu.try_allocate(num_blocks) or []
                if len(block_ids) < num_blocks:
                    return

            self._radix.insert(token_ids, block_ids if block_ids else list(range(num_blocks)))
            now = time.time()
            self._tier_gpu[key] = _CacheEntry(
                past_key_values=past_key_values,
                num_blocks=num_blocks,
                block_ids=block_ids,
                last_access_ts=now,
                last_hit_ts=now,
            )
            self._tier_gpu.move_to_end(key)
            self._key_to_tier[key] = "gpu"

            if self._redis and self._redis_publish_on_populate:
                try:
                    pkv_cpu = _move_pkv_to_cpu(past_key_values)
                    self._redis.put(list(key), pkv_cpu, node_id=self.node_id)
                except Exception:
                    pass

    def match(self, scope: str, token_ids: List[int]) -> MatchPlan:
        """匹配最长已缓存 prefix，返回 tier（gpu/cpu/ssd/redis）。"""
        result = self._radix.match(token_ids)
        if result.matched_len == 0 and self._redis:
            redis_matched, redis_pkv = self._redis.match_longest_prefix(token_ids)
            if redis_matched > 0 and redis_pkv is not None:
                key = tuple(token_ids[:redis_matched])
                result = PrefixMatchResult(
                    matched_len=redis_matched,
                    block_ids=[],
                    cache_key=key,
                )
                tier = "redis"
            else:
                return MatchPlan(matched_len=0, blocks=[], tier="gpu")
        elif result.matched_len == 0:
            return MatchPlan(matched_len=0, blocks=[], tier="gpu")
        else:
            key = result.cache_key or tuple(token_ids[: result.matched_len])
            tier = self._key_to_tier.get(key, "gpu")
            with self._lock:
                if key in self._tier_gpu:
                    self._tier_gpu[key].last_hit_ts = time.time()
                    self._tier_gpu.move_to_end(key)
                elif key in self._tier_cpu:
                    self._tier_cpu[key].last_hit_ts = time.time()
                    self._tier_cpu.move_to_end(key)

        blocks = [
            BlockSpec(
                block_id=f"{scope}:0:{result.matched_len}",
                valid_len=result.matched_len,
                start_token_idx=0,
                end_token_idx=result.matched_len,
            )
        ]
        plan = MatchPlan(
            matched_len=result.matched_len,
            blocks=blocks,
            tier=tier,
        )
        plan._cache_key = key  # type: ignore[attr-defined]
        return plan

    def prefetch(self, plan: MatchPlan) -> AsyncHandle:
        """启动异步 prefetch。GPU 层立即可用；CPU/SSD 层异步迁移到 GPU。"""
        tier = plan.tier
        key = getattr(plan, "_cache_key", None)
        self._handle_counter += 1
        hid = f"kv_cache_native_{self._handle_counter}"

        if tier == "gpu" or key is None:
            return AsyncHandle(id=hid, deadline_ts=0.0, status="done")

        if tier == "redis" and self._redis is None:
            return AsyncHandle(id=hid, deadline_ts=0.0, status="done")

        event = threading.Event()
        self._pending_prefetch[hid] = (event, key, tier)
        self._prefetch_executor.submit(self._do_prefetch, hid, key, tier)
        return AsyncHandle(id=hid, deadline_ts=0.0, status="pending")

    def _do_prefetch(self, handle_id: str, key: tuple, tier: str) -> None:
        """后台执行 CPU/SSD → GPU 迁移。"""
        try:
            if tier == "cpu" and key in self._tier_cpu:
                entry = self._tier_cpu[key]
                pkv_gpu = _move_pkv_to_device(entry.past_key_values, self.device)
                with self._lock:
                    if key in self._tier_cpu:
                        self._tier_cpu.pop(key)
                        if self._mempool_cpu and entry.block_ids:
                            self._mempool_cpu.recycle_blocks(entry.block_ids)
                    self._evict_gpu_if_needed(entry.num_blocks)
                    gpu_block_ids: List[int] = []
                    if self._mempool_gpu and self.max_gpu_blocks > 0:
                        gpu_block_ids = self._mempool_gpu.try_allocate(entry.num_blocks) or []
                        if len(gpu_block_ids) < entry.num_blocks:
                            self._mempool_cpu.recycle_blocks(entry.block_ids)
                            return
                    self._tier_gpu[key] = _CacheEntry(
                        past_key_values=pkv_gpu,
                        num_blocks=entry.num_blocks,
                        block_ids=gpu_block_ids,
                        last_access_ts=time.time(),
                        last_hit_ts=time.time(),
                    )
                    self._key_to_tier[key] = "gpu"
            elif tier == "redis" and self._redis:
                pkv = self._redis.get(list(key))
                if pkv is not None:
                    pkv_gpu = _move_pkv_to_device(pkv, self.device)
                    num_blocks = self._num_blocks(list(key))
                    with self._lock:
                        self._evict_gpu_if_needed(num_blocks)
                        gpu_block_ids: List[int] = []
                        if self._mempool_gpu and self.max_gpu_blocks > 0:
                            gpu_block_ids = self._mempool_gpu.try_allocate(num_blocks) or []
                        self._tier_gpu[key] = _CacheEntry(
                            past_key_values=pkv_gpu,
                            num_blocks=num_blocks,
                            block_ids=gpu_block_ids,
                            last_access_ts=time.time(),
                            last_hit_ts=time.time(),
                        )
                        self._key_to_tier[key] = "gpu"
            elif tier == "ssd" and self.ssd_dir and key in self._tier_ssd:
                path = self._tier_ssd.get(key)
                if path and Path(path).exists():
                    import pickle
                    with open(path, "rb") as f:
                        pkv = pickle.load(f)
                    pkv_gpu = _move_pkv_to_device(pkv, self.device)
                    num_blocks = self._num_blocks(list(key))
                    with self._lock:
                        self._tier_ssd.pop(key, None)
                        self._evict_gpu_if_needed(num_blocks)
                        gpu_block_ids = []
                        if self._mempool_gpu and self.max_gpu_blocks > 0:
                            gpu_block_ids = self._mempool_gpu.try_allocate(num_blocks) or []
                        self._tier_gpu[key] = _CacheEntry(
                            past_key_values=pkv_gpu,
                            num_blocks=num_blocks,
                            block_ids=gpu_block_ids,
                            last_access_ts=time.time(),
                            last_hit_ts=time.time(),
                        )
                        self._key_to_tier[key] = "gpu"
        finally:
            if handle_id in self._pending_prefetch:
                ev, _, _ = self._pending_prefetch.pop(handle_id)
                ev.set()

    def wait(
        self,
        handle: AsyncHandle,
        policy: WaitPolicy,
        deadline_ts: float = 0.0,
    ) -> WaitResult:
        """等待 prefetch 完成。"""
        if handle.id not in self._pending_prefetch:
            return WaitResult(ready=True)
        event, _, _ = self._pending_prefetch.get(handle.id, (None, None, None))
        if event is None:
            return WaitResult(ready=True)
        timeout = max(0.1, (deadline_ts - time.time()) if deadline_ts > 0 else 20.0)
        if policy == WaitPolicy.WAIT_COMPLETE:
            event.wait(timeout=timeout)
        else:
            event.wait(timeout=min(timeout, 0.5))
        ready = event.is_set() if event else True
        return WaitResult(ready=ready, timed_out=not ready)

    def get_past_key_values(self, plan: MatchPlan) -> Optional[Any]:
        """返回 HF 格式 past_key_values（需在 wait 之后调用）。"""
        key = getattr(plan, "_cache_key", None)
        if key is None:
            return None
        with self._lock:
            if key in self._tier_gpu:
                return self._tier_gpu[key].past_key_values
        return None

    def warmup_from_prefill(
        self,
        model: Any,
        tokenizer: Any,
        device: str,
        prefix_text: str,
        add_special_tokens: bool = False,
    ) -> bool:
        """运行 prefill 并缓存 KV。"""
        if model is None or tokenizer is None:
            return False
        enc = tokenizer(
            prefix_text,
            return_tensors="pt",
            add_special_tokens=add_special_tokens,
        )
        input_ids = enc["input_ids"]
        prefix_ids = (
            input_ids[0].tolist()
            if hasattr(input_ids, "tolist")
            else list(input_ids[0])
        )
        if not prefix_ids:
            return False
        try:
            import torch
            inp = input_ids.to(device)
            with torch.inference_mode():
                out = model(input_ids=inp, use_cache=True)
            self.populate(prefix_ids, out.past_key_values)
            return True
        except Exception:
            return False

    def __len__(self) -> int:
        return len(self._tier_gpu) + len(self._tier_cpu) + len(self._tier_ssd)

    def reset(self) -> None:
        """清空所有层级。"""
        with self._lock:
            self._tier_gpu.clear()
            self._tier_cpu.clear()
            self._tier_ssd.clear()
            self._key_to_tier.clear()
            self._radix = RadixTreeCache(block_size=self.block_size)
            if self._mempool_gpu:
                self._mempool_gpu.reset()
            if self._mempool_cpu:
                self._mempool_cpu.reset()

    def close(self) -> None:
        """关闭 Redis 连接等资源。"""
        if self._redis is not None:
            self._redis.close()
            self._redis = None
