# AgenticTraceReplayer 与 Metrics Collector：工程规格

目标：换掉 trace 来源或 serving 引擎，仍能按同一协议重放冻结工作流、隔离反馈可见性、独立确认编排收益。**1:1 指 RouteInfra 干预协议一致，不指替代负载与 XPerf 的数据、生成器或分数等价。**

## 数据流与复用

<div class="arch-wrapper">
<div class="arch-box arch-data"><strong>TraceSource</strong>（XPerf / MLCommons / 自建）→ <strong>FrozenTrace</strong>（DAG、到达、制品摘要）</div>
<div class="arch-box arch-application"><strong>独立 asyncio 注入与 DAG 执行</strong> → <strong>EngineAdapter</strong>（vLLM / SGLang）→ 流式响应</div>
<div class="arch-box arch-infrastructure"><strong>MetricsCollector</strong>（客户端 / 引擎 / GPU）→ <strong>ProbeReceipt</strong> → 按实验臂投影可见字段</div>
<div class="arch-box arch-ai"><strong>规划器</strong> → <strong>ActionContract</strong> → <strong>TransitionPlan</strong> → 独立确认 → 净收益审计</div>
</div>

复用 [vLLM paced runner](../scripts/run_vllm_paced_graph_feedback.py) 的进程生命周期、冷启动和请求审计；不复用其合成 prompt-length trace 作为 agentic 工作流证据。复用 [Edge Agentic smoke](../scripts/run_edge_agentic_replay_smoke.py) 固定上游 runner 和工具检查，把原协议保留为独立 adapter。复用 [Anti-Prior/PFG](ANTI_PRIOR_AND_POST_FEEDBACK_GAIN.md) 的冻结决策和失败计账。以下均为接口规格，不标为已接入能力。

| 接口 | 输入 → 输出与责任 |
|---|---|
| `TraceSource.import_trace` | 源版本、访问/许可清单、原始 trace → `FrozenTrace` + 无法映射字段清单；拒绝缺关键语义的输入 |
| `AgenticTraceReplayer.run` | `FrozenTrace`, `EngineSession`, `ReplayPolicy` → append-only `ReplayReceipt`；父子失败传播、取消、超时与尾部排空有确定语义 |
| `EngineAdapter` | `probe_capabilities`, `start`, `stream`, `snapshot`, `drain`, `apply_transition`, `stop`；能力和指标映射绑定版本，未支持显式返回原因 |
| `MetricsCollector.collect` | 客户端事件、原始 `/metrics`、可选 spans 与 GPU 采样 → 归一指标及来源、单位、误差、覆盖率 |
| `ActionGate.authorize` / `confirm` | 父方案、字段级许可、预测边界 → 拒绝或受限变更；实测正确性、SLO、峰值显存和收益 → 决定是否接受 |

## Replay 合同：到达不等于提交

`FrozenTrace.v1` 保存 `source_revision`, `family_id`, `workflow_id`, `trace_sha256`, `split`；每个节点记录 `node_id`, `kind`（`llm/tool/barrier`）, `parents[]`, `release_offset_ns`, 可选 `recorded_delay_ns`, `turn_role`，以及 payload 引用、模型/tokenizer/template 摘要、输出上限及预期工具调用。重复/派生 trace 必须继承 `family_id`。载荷独立保存；发布审计收据不含原始 prompt、工具输出或密钥。明确每条时间是原始观测还是合成调度，导入 BurstGPT 一类请求负载时，附加工具 DAG 必须标为合成。

- **根节点开环。** 使用单调时钟绝对截止点：`due = t0 + release_offset_ns`。独立进程负责释放事件；下游满载不能把后续根到达整体延后。预注册足够的连接、CPU 和队列容量；容量用尽记 overflow，不悄悄丢弃或批内重排。
- **后继依赖驱动。** `eligible = max(t0 + release_offset_ns, max(parent.completed_ns) + recorded_delay_ns)`；工具节点若已模拟 `recorded_duration_ns`，其后继不得再扣一次同一工具等待。`release_offset_ns` 是来源定义的下界，不是强行把后继固定到原始观测完成时间。根 release、依赖满足、实际注入、HTTP 发送、首 token、末 token、完成分别记录。父节点失败时标记后继阻塞并保留 workflow 分母；业务失败不自动重试。
- **两种模式不混计。** `recorded_control_flow` 重放固定消息和录制工具结果，不执行源码或外部工具；若强制输出，标记 capability 与具体实现，并独立计分，绝不据此声称 live agent 正确。`checked_generation` 检查实际生成和工具动作，用录制工具结果或可重复 stub；协议内工具不一致即失败，不能用录制结果遮盖。报告 token ID 校验覆盖率；API 只给 token count 时不能宣称精确 token 等价。
- **注入与服务分账。** driver lag 用 `actual_injected - eligible`；服务端/网络等待从实际注入或请求发送计，端到端体验从计划到达计。关联采集器使用同主机单调时钟或校时并给误差；没有可靠 request/span ID 关联，只汇报窗口级指标。相同版本做空载与饱和回环，测试延迟父节点、扇入、超时、丢失 SSE、客户端背压和依赖不绕过。

## 状态采集与双门禁

| 数据来源 | 采集口径与不可替代项 |
|---|---|
| 客户端计时/流 | 各节点与完整 workflow 完成、请求 TTFT、输出上限、usage、错误；首个有效 token 不是首个 SSE chunk。单 token 的 TPOT 不定义；无逐 token 时间只报告可得到的 TPOT 或 chunk 间隔，不冒充 ITL |
| vLLM / SGLang Prometheus | 原始 scrape、时间戳、instance/worker、引擎 commit、metric mapping：可用时归一队列、运行请求、prefix cache 查询与命中、KV 使用量及 latency histogram；counter reset 不取假差值，histogram 只合并兼容桶，不平均 P99 |
| 版本化 engine spans / 事件 | 有关联 ID 才拆 queue/prefill/decode、KV 迁移、捕获/逐出/重捕获、drain/restart；无信号记 `not_observed`，禁止由 TTFT 或 GPU 利用率补写某个原因 |
| GPU 采样 / 定向 profiler | 每卡峰值、时钟、温度、带宽或 kernel 事件。限时单独 probe；采集器开/关成对复测，扣成本并报告观测误差，审计端保留原始结果 |

后端依据版本化官方文档配置：[vLLM Metrics](https://docs.vllm.ai/en/stable/design/metrics/)；[SGLang Production Metrics](https://docs.sglang.io/docs/references/production_metrics)（需启用指标）。引擎探测必须完成真实生成、确认输出上限、context 无截断、流式字段、指标暴露和变更能力；不能按引擎名字推断接口能热改。

**约束神谕分成静态与实测。** 静态校验模型/精度、可变字段、并发/上下文、每卡设备约束。常规张量 KV 在可验证布局上按 `2 × 本地层数 × 本地 KV heads × head_dim × dtype 字节 × 分配槽` 估算；槽按引擎 block 向上取整，并显式处理共享前缀、拷贝、TP 复制、CUDA Graph 池、权重、工作区和余量。减不掉的必要占用下界超物理预算才标 `PROVABLY_INFEASIBLE`；保守上界越过策略配额则拒绝或缩小探测，不能标为必然 OOM。布局不可比较、算法不是该公式的假设或可用显存未知时拒绝自动批准；静态公式不证明 P99 或输出分布。实测门禁覆盖语义/工具动作、输出上限、冻结尾延迟、工作流任务成功和峰值显存。有损 KV 配置不混入无损菜单；采样路径需独立质量协议，固定重放不证明分布无损。

**测量神谕产生诊断卡，不给未经验证的因果结论。** `ProbeReceipt` 分开记录 `observation`、`hypothesis`、`candidate_intervention`、`predicted_signature`、`alternatives` 和 `missing_signals`。例如 prefill 排队和 KV 搬运都能抬高 TTFT；先冻结另一因素并改变一项，有阶段观察支持后再用组合干预检查交互。每次试验用父/子 diff 执行字段级作用域验证；首轮只开放一个后端的一项动作。改变配置若只支持重启，就记录独立实例的启动、冷缓存和停顿；自动变更仅限隔离实验，不让 LLM 发命令或接管生产。

## Fallback 与验收

- **先用真实上游制品过门。** 用仓库已固定的 Edge Agentic 参考轨迹继续验证输出限制、prompt、工具动作；既有 27 轮端点检测仍有上游 inline checker 失败，不能进入确认。MLPerf v6.1 Edge Agentic 的官方单流性能 replay 与 BFCL 单轮准确率分开记录；Datacenter RAG 是另一负载，不是所谓 Datacenter Agentic 轨迹。
- **主协议不等 XPerf。** 先让一条来源可追溯的工作流通过 golden fixture；再用经许可的真实 DAG 或明确标注的合成并发 trace 验证跨工作流互扰。XPerf 原文仍承诺开源，2026-12-06 查阅论文与作者实验室页面未核实官方代码和可用 trace。若可获得，钉住许可、提交和数据摘要，从同一原始 trace 比较官方与 RouteInfra 的节点/边、请求载荷、根到达、工具等待、并发轨迹及完整性；任一项过不了就分 cohort 报告，不宣称等价。
- **48 小时工程目标是协议 smoke，不是论文主结果。** 依次交付 schema/校验、独立注入＋DAG、复用 HTTP、原始指标和字段映射、golden 审计。随后才在独立真实工作流预验证安全盈利、合规不回本、硬门禁拒绝；无可区分动作时不启动确认性 LLM 比较。记录运行环境、成本、收据、错误样本和导入损失，不用模拟或空指标补齐。

依据：[XPerf 原文](https://arxiv.org/abs/2608.20370)、[作者实验室](https://platformxlab.github.io/publications.html)、[MLPerf v6.1 项目表](https://docs.mlcommons.org/inference/index_gh/)、[Edge Agentic 官方参考](https://github.com/mlcommons/inference/tree/master/language/edge-agentic)。
