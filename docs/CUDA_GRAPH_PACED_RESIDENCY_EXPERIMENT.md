# G1：固定 Flash 的 paced Graph 驻留反转实验

本实验是 [编排反馈路线图](ORCHESTRATION_FEEDBACK_EXPERIMENT_ROADMAP.md) 中 G1
的机制门。它检验相同 shape 频数、不同复用间隔能否产生不同的部署决定；不检验
LLM 是否学会使用反馈。

## 预注册决策

- 固定 FP16 causal Flash SDPA 和输入生产合同 `x + 0.125 → device buffer`。
- 成对 trace 有完全相同的 shape 边际频数和请求总数：`clustered` 连续复用首个
  shape；`spread` 在两个 shape 间交错。
- 比较 eager 与一槽 Graph lease。目标 shape 在服务开始前预热；新 shape 不触发
  捕获，只走 eager；空闲超过一个预定到达槽后 Graph 逐出，不重捕获。
- 每个请求通过独立 paced producer 进入队列，实际测 submit lag、排队等待、服务时间
  和 scheduled-arrival-to-completion；计入一次捕获费用。硬门为 p99 ≤20 ms、
  p99 submit lag ≤2 ms、额外分配显存 ≤16 MiB。净收益差至少 5 ms 才分类为 lease
  或 eager，其间区域记为 undetermined。
- 三个 seed；动作顺序逐 worker 随机化。晋级需至少两个完整 family 的 clustered
  在所有重复中有净收益、spread 在所有重复中为负，且两边都过硬门。

算子、显存上限、SLO 和分类边界都在 GPU 实跑前写入协议。频数和复用次序是唯一区别；
计时包含同步的设备执行与主机调用，但不包含正确性 oracle。

## 实跑结果

NVIDIA RTX 5060 Ti 完成 36 个 paced trace cells、342,144 个请求。每个 cell 在
请求前验证 eager/Graph 路径及两套变换输入；请求期间按同样的两个输入 fixture
轮换执行，并检查路径计数合同。最大额外显存约 16.62 MiB，出现在 family 2 的 lease
条件，超过 16 MiB 硬门，因此该 family 的结果无效而不是“eager 胜”。

| Family / shape | 每种 shape 数 | Clustered：lease 净服务收益，中位数（3 seed） | Spread：lease 净服务收益，中位数 | P99 到达至完成（eager / lease，中位数） | 额外显存（eager / lease，中位数） | 判定 |
|---|---:|---:|---:|---:|---:|---|
| 0: 144 / 192 | 6,500 | +39.53 ms | −28.63 ms | 0.142 / 0.101 ms（clustered） | 2.06 / 2.63 MiB | 两种 pattern 的重复均通过门 |
| 1: 536 / 600 | 7,500 | +36.17 ms | −26.79 ms | 0.156 / 0.140 ms（clustered） | 7.38 / 9.48 MiB | 两种 pattern 的重复均通过门 |
| 2: 1000 / 1064 | 256 | −23.54 ms | −23.42 ms | — | 12.72 / 16.62 MiB | lease 超显存门，弃权 |

Family 0 和 1 中，集中复用的三个 seed 都在扣掉约 23 ms 的预热成本后净赚；
交错 trace 的唯一一次 graph hit 不足以回本。由此得到**机制级可辨别边界**：
shape 直方图相同，复用间隔仍可反转动作价值。Family 2 不能作为反先验亏损证据，
因为资源硬门拒绝了该配置。20 ms SLO 在这批合成工作负载上并不紧，观察 P99 远低
于门槛；它只能证明未触发本轮尾延迟拒绝，不能作为尾延迟改善证据。

这项结果通过预注册的 G1 机制门，但不足以启动正式 LLM 效用主实验：只有两个
有效 trace family，且生产节点是合成逐元素变换，不是模型 QKV 投影或整模型 serving。
下一步应冻结至少 8–12 个独立 trace family 作机制/校准集，加入多样复用距离、
抢占和冷/热初态；按整个 family 留出确认反转。之后先跑等预算 feedback-vs-blind
行为实验，再用更大的独立集合和成本感知非 LLM 基线评估净效用。不得把本轮 342k
请求当作 342k 独立实验单位。

## 复现与边界

- 命令：`python scripts/run_cuda_graph_paced_residency.py --output <new-dir>`
- Runner: `scripts/run_cuda_graph_paced_residency.py`
- Tests: `tests/test_cuda_graph_paced_residency.py`
- Frozen protocol and raw per-worker receipts:
  `benchmark_results/cuda-graph-paced-residency-v1/`
- Tests additionally cover stable reversal, fail-closed SLO behavior, and
  one-time capture cost accounting.

这是单 GPU、单算子、同步执行的机制实验。队列由真实 open-loop producer 到达，但
不是 vLLM/SGLang serving；输入生产是控制变量而非真实模型层。无 LLM 调用、无工具等待、
无 KV 迁移；不据此声称线上净收益、模型反馈增益或工作流泛化。
