# KV 缓存原生实现

框架内多级 KV 缓存与分布式共享，**无外部项目依赖**。

## 特性

- **多级缓存**：GPU（热）→ CPU（温）→ SSD（冷，可选）
- **Block 级 mempool**：evict_ratio / evict_start_threshold
- **异步 prefetch**：CPU/SSD → GPU 迁移
- **RadixTree prefix 匹配**
- **hit_reward_seconds**：频率感知宽限，近期命中免 eviction
- **HF 格式 past_key_values**：供 decode-only 注入
- **Redis 分布式共享**（可选）

## 使用

### fusion_infer 引擎

```python
extra = {
    "use_kv_cache_native": True,  # 或 use_flexkv_native（兼容）
    "kv_cache_block_size": 16,
    "kv_cache_max_gpu_blocks": 256,
    "kv_cache_max_cpu_blocks": 512,
    "kv_cache_evict_ratio": 0.1,
    "kv_cache_evict_start_threshold": 0.9,
    "kv_cache_hit_reward_seconds": 60,
    "kv_cache_ssd_dir": "/tmp/kv_cache_ssd",
}
config = EngineRunConfig(
    engine="fusion_infer",
    model_path="path/to/model",
    extra=extra,
)
```

### 直接使用

```python
from routeinfra.native.kv_cache import KVCacheNativeAdapter

kv = KVCacheNativeAdapter(block_size=16, max_gpu_blocks=0, max_cpu_blocks=0)
kv.populate(token_ids, past_key_values)
plan = kv.match(scope="req1", token_ids=token_ids)
if plan.tier != "gpu":
    handle = kv.prefetch(plan)
    kv.wait(handle, WaitPolicy.WAIT_COMPLETE)
pkv = kv.get_past_key_values(plan)
```

### 分布式 Redis

```python
extra = {
    "use_kv_cache_native": True,
    "kv_cache_redis_url": "redis://localhost:6379/0",
    "kv_cache_redis_namespace": "my_app",
    "kv_cache_redis_ttl_seconds": 3600,
    "kv_cache_node_id": 0,
}
```

## 与 RadixTreeKVCacheAdapter 对比

- **KVCacheNativeAdapter**：多级缓存、Block mempool、异步 prefetch、Redis 分布式
- **RadixTreeKVCacheAdapter**：单级内存，无 eviction，接口更简单
