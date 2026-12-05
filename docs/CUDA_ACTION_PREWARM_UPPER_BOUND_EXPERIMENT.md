# CUDA Graph Prewarm Upper-Bound Experiment
# CUDA Graph 预热上界实验

## First-principles decision

The request-triggered experiment failed because capture happened on the request
path. Before comparing LLM decisions, test the strongest plausible version of
the same fixed-Flash action: capture every exact shape before service begins,
keep all of those graphs resident, and charge all capture time to the
deployment. If even this generous policy has no positive replay savings, moving
capture off-path cannot rescue its amortized value in this implementation.

上一轮请求触发建图失败，原因之一是捕获占用请求路径。进入 LLM 对照前，先测固定
Flash 下该动作的宽松上界：服务开始前捕获所有精确 shape、全部常驻，并将所有捕获
成本计入部署。如果这种宽松策略连重放净收益都没有，把捕获移出请求路径也无法让
当前实现获得正的摊销收益。

## Frozen measurement

- Reuse the three untouched trace families (1–3) and three new seeds
  (91009, 91019, 91033).
- For each of four exact shapes, capture and warm one FP16 causal Flash SDPA
  graph before measuring requests. All four graphs coexist.
- Randomize 128 eager/graph pairs per shape and seed. Both paths use the same
  device-resident Q/K/V tensors; graph replay includes copying all three into
  captured static input buffers. Eager uses the tensors directly.
- Synchronize each operation and measure host wall latency. Correctness checks
  run outside the timed interval; captured graphs are also tested with changed
  inputs to reject stale-input false positives.
- Report total prewarm capture cost, paired per-request savings, peak extra
  allocated memory, and break-even reuses. Predeclared payback horizon: 100
  requests. No LLM is called.

沿用三个未参与校准的 trace family（1–3）与三个新 seed。每个 shape 在计时前创建并
预热一个 FP16 causal Flash SDPA graph，四个 graph 同时常驻。每个 shape/seed 随机
交错测量 128 对 eager/graph；两路径使用同一组设备端 Q/K/V，Graph 路径包含三次
输入复制，eager 直接使用输入。每次操作同步并记录主机墙钟时延；正确性检查在计时
区间外执行，并通过改变输入验证捕获图没有错误地复用旧输入。回本期限预先固定为
100 个请求，不调用 LLM。

## Results

| Held-out family | Median eager-minus-graph latency per request | Positive in all three seeds? | Four-graph capture cost | Estimated break-even |
|---|---:|---:|---:|---:|
| 1 | −2.195 μs | no | 76.45 ms | none |
| 2 | −2.282 μs | no | 76.28 ms | none |
| 3 | −2.171 μs | no | 77.75 ms | none |

Negative savings means graph replay was slower. Every per-shape comparison was
also negative in all three seeds. Across nine fresh-process cells, 9,216
request timings passed output validation; peak extra allocation was
6,710,272 bytes, under the 16 MiB limit. The frozen decision is
`advance=false`.

负 savings 表示 Graph 重放更慢。每个 shape 在三个 seed 下也都表现为重放更慢。
九个独立进程实验共收集 9,216 个请求时延样本，输出校验全部通过；额外显存峰值
6,710,272 字节，低于 16 MiB。冻结门禁结论为 `advance=false`。

## Interpretation

This experiment isolates a stronger reason not to continue the current action:
the replay path itself loses about 2.2 μs/request before charging any capture
cost. Therefore the measured all-shapes-prewarmed policy has no break-even
horizon; no positive capture amortization can compensate for a per-request
regression. This is stronger than merely observing that on-demand capture
violates p99.

It is not a universal result about CUDA Graphs. The tested replay path stages
Q/K/V with three `copy_` operations and synchronizes each request, while the
eager baseline directly consumes already-resident inputs. A production runtime
may have different buffer ownership, batching, launch overhead, or graph-safe
input staging. The next valid experiment must change that data-path contract
explicitly, keep semantic input equivalence, and charge any staging/buffering
work; it should not just hide the copies or omit capture cost. Until then, do
not spend LLM feedback budget comparing policies that cannot pass the
deterministic action gate.

这比“按需捕获违反 p99”更明确：当前重放路径在计入任何捕获成本前，每请求已慢约
2.2 μs，因此没有可回本的期限。需要限定结论：这里的 Graph 路径用三次 `copy_`
搬运 Q/K/V，并逐请求同步；eager 直接消费已驻留输入。生产运行时的 buffer 所有权、
批处理、launch overhead 和输入 staging 可能不同。下一轮必须明确改变数据路径合同、
保持输入语义等价，并核算 staging/buffering 全部工作；不能只把复制隐藏掉或漏计捕获
成本。在 deterministic action gate 通过前，不进入 LLM 反馈策略比较。

## Artifacts and limits

- Runner: `scripts/run_cuda_action_prewarm_upper_bound.py`
- Tests: `tests/test_cuda_action_prewarm_upper_bound.py`
- Protocol, per-seed receipts, and summary:
  `benchmark_results/cuda-action-prewarm-upper-bound-20261204-v3/`
- One RTX 5060 Ti, synthetic fixed-shape families, one operator and one
  synchronous request-call contract. This is not a production serving result
  or a general statement that CUDA Graphs are slower.
