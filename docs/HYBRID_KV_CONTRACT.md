# Hybrid KV Contract

## Purpose

这份文档定义 `remote/local hybrid KV` 的最小 contract，确保 runtime、telemetry、benchmark 和测试对同一套语义达成一致。

## Main Path

主线路径仍然是：

`remote-first + local fallback + put-back + second-hit local reuse`

其中：

- `remote-first` 表示远程 KV 是优先尝试的命中来源
- `local fallback` 表示远程 miss、partial、timeout 或未暴露可用 KV 时，本地缓存可以接管
- `put-back` 表示远程返回的可用 KV 会写回本地缓存
- `second-hit local reuse` 表示同 prefix 的后续请求即使远程退化，本地也应能直接复用

## Match Semantics

`HybridKVStoreAdapter.match(scope, token_ids)` 需要同时查询：

- `remote plan`
- `local plan`

并返回两者中 `matched_len` 较大的那个 plan，同时把双路 plan 挂在返回对象上，供后续 `prefetch / wait / get_past_key_values` 使用。

约束：

- `matched_len` 表示“可候选复用的 prefix 长度”
- 它不是最终可用长度，最终可用长度由 `wait_result.effective_len` 决定

## Prefetch / Wait Semantics

### 1. Remote Hit

当远程存在命中且达到 prefetch 阈值时：

- 触发 remote prefetch
- `kv_prefetch_attempted = true`
- `wait_result.effective_len` 由远程返回的真实可用长度决定

### 2. Local-Only Hit

当远程 miss、本地 hit 时：

- 不应触发真实 remote prefetch
- `kv_prefetch_attempted = false`
- `wait_result.ready = true`
- `wait_result.effective_len = local_matched_len`

### 3. Remote Timeout With Local Fallback

当远程原本命中，但 wait 超时，而本地已有可用 KV 时：

- 请求仍可继续执行
- `wait_result.ready = true`
- `wait_result.effective_len = local_matched_len`
- `wait_result.timed_out = true`
- `kv_prefetch_timeout = true`

换句话说：

- `prefetch timeout` 是远程侧事实
- 它不应因为 local fallback 成功而被吞掉

### 4. Partial Remote Hit

当远程只准备好了部分 KV 时：

- `wait_result.effective_len` 必须使用真实可用长度
- runtime 不得把 `matched_len` 误当成最终有效长度

## get_past_key_values Semantics

`get_past_key_values(plan)` 的数据来源必须与 `wait` 选中的来源保持一致：

- 如果 `wait` 选中 remote，则优先取 remote KV
- 如果 `wait` 选中 local，则直接取 local KV
- 如果 remote 返回 `None`，但 local 有值，则回退 local

## Put-Back Semantics

当 remote 返回可用 KV 且 `use_put_back = true` 时：

- 将远程返回的 prefix KV 写回本地缓存
- put-back 的长度必须使用 `effective_len`
- 不得把尚未真正可用的远程长度写回本地

## Telemetry Contract

每次请求至少要稳定产出以下字段：

- `kv_matched_tokens`
- `kv_effective_cache_hit_tokens`
- `kv_prefetch_attempted`
- `kv_prefetch_timeout`

解释：

- `kv_matched_tokens`：remote/local 双路 match 后得到的候选长度
- `kv_effective_cache_hit_tokens`：真正进入 decode-only 或 fallback 复用的长度
- `kv_prefetch_attempted`：是否真的发起了 remote prefetch
- `kv_prefetch_timeout`：remote wait 是否超时

## Test Matrix

最少要覆盖以下分支：

- remote hit -> decode-only success
- remote hit -> put-back -> second-hit local reuse
- remote timeout -> local fallback
- remote miss -> local-only hit
- partial remote hit -> `effective_len < matched_len`
- mixed partial-hit -> timeout fallback

## CI Expectation

默认 CI 不应依赖外部 FlexKV 服务。

因此：

- remote/hybrid integration tests 统一基于 `mock://...`
- mock remote runtime 必须支持 deterministic `hit / miss / timeout / partial-hit`
