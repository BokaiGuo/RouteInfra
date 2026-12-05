# RouteInfra：用实测反馈改进推理编排

本页记录执行顺序和验收门禁，不替代用户提供的完整研究方案。第一项执行是 G1，
论文主实验是 S1/W1；不把 CUDA Graph 机制证据替代真实 serving 或 workflow 结果。
既有 HPC/MLIR→CUDA 代码保留为 OPERATOR 研究线，独立评分。
基准分层、XPerf 可用性门和 MLPerf Edge Agentic 过渡实验见
[Agentic Serving Benchmark Strategy](AGENTIC_SERVING_BENCHMARK_STRATEGY.md)。

| 任务 | 固定与开放的动作 | 验收与位置 |
|---|---|---|
| G1 | 固定 Flash；开放捕获、驻留、逐出与 eager 回退；输入所有权作为显式合同 | 先在新配对 trace 测同频数不同复用距离的机会；反转未发生照样保留。过门后比较 A 和成本感知强规则。 |
| G2 | 固定模型、引擎版本和实现；开放引擎支持的 Graph 模式及捕获规格 | 复用现有 vLLM paced HTTP runner；此前全局 Graph 开关实验仅作 pilot。用独立负载窗口评估 native/eager/调优器。 |
| S1 | 固定模型、总 GPU 数、开放环输入；开放 P/D 分配及受支持的交接动作 | 校准两类 TTFT 相近的状态：prefill 排队与 KV 交接慢。用队列与传输的独立测量、固定总资源的干预确认原因。做 A 与 B。 |
| S2 | 固定模型、引擎与资源配额；开放 P/D × KV | 跑父计划、P/D-only、KV-only、联合四格，再归因交互；共同语法下分报封闭和开放组合实验。 |
| W1 | 固定工具结果及逻辑；开放经过验证的 keep、重算、恢复或预取 | 按完整工作流家族留出顺序、分支及重试/取消；共租户、取消与前缀失效纳入验证。做 A 与 B。 |

## 冻结边界与审计

- A：共享父计划、历史、初始状态、首探针、测量上限。共同冻结暂定动作，真实组和
  盲组只改变观测内容；错配反馈仅在隔离审计，禁止部署。两组均承担首测费用。
- B：不强制首测。以相同墙钟/GPU 配额比较保留父计划、引擎默认或强规则、成本感知
  非 LLM 搜索和 LLM。离线穷举只作机会参照。规则和模型看到同一决策时可用事实。
- 逐决策收据须绑定固定 `OperatorVariant`、授权 `ExecutionAction`、所选
  `ProbeAction` 与运行时推导的 `TransitionPlan`；记录反馈前决定、反馈后决定、
  声明的依据与独立评估结果。历史只用于提名，部署必须按目标上下文独立确认。
- 分报行为 PFG 和效用 PFG；无效、超时和错误停止留在分母。捕获只计一次；分别保存
  在线支出、研究确认开销、GPU·秒、墙钟和模型用量。没有共同价格口径不相加。
  正确性、尾延迟和峰值显存独立设门；只能改善延迟时不声称释放 GPU 成本。
- Pilot 不进入主统计。以 trace 对、负载家族或完整 session 为独立单位；不视请求、
  token 或 seed 为独立任务。先判定反馈收益及相对非 LLM 的净价值，再做主动探针、
  扁平/分层、DyScope 宽权限分配、遥测表达、历史、工作流结构、热/冷成本和停止消融。

当前证据包括 [G1 输入交接实测](CUDA_GRAPH_INPUT_OWNERSHIP_EXPERIMENT.md)、
[G1 paced 驻留反转实测](CUDA_GRAPH_PACED_RESIDENCY_EXPERIMENT.md)、
[G1 回本线留出验证](CUDA_GRAPH_REUSE_PAYBACK_EXPERIMENT.md)、
[G1 全 trace 平衡配对与负对照](CUDA_GRAPH_BALANCED_RESIDENCY_EXPERIMENT.md)、
[G1 eager 慢段诊断](CUDA_EAGER_TIMING_DIAGNOSTIC.md)、
[G1 CUDA API 与 kernel 活动追踪](CUDA_EAGER_ACTIVITY_TRACE.md)、
[G1 CPU 分核干预](CUDA_GRAPH_CPU_LAYOUT_EXPERIMENT.md)、
[G1 小效应与大效应分线验证](CUDA_GRAPH_RESOLUTION_TRACKS.md)、
[G1 真实重捕获](CUDA_GRAPH_RECAPTURE_EXPERIMENT.md)、
[G1 独立进程注入](CUDA_GRAPH_PROCESS_INGRESS.md) 和
[G2 全局 Graph 开关先导](VLLM_PACED_GRAPH_FEEDBACK_EXPERIMENT.md)。这些都不算
S1/W1 主证据。G1 在两个 family 观察到正/负动作价值反转，第三个 family 因显存门
弃权；靠近回本线的 6 个新家族中没有稳定反转。平衡配对仍未通过
G1 推进门禁：eager/eager 校准差异最大 81.02 ms，8 条留出 trace 均未决。
两段有效活动追踪将差异指向提交跨度及 kernel 间空档，但无法解释所有
无插桩波动。分核控制有 5/6 块进入 5 ms，但最大有效差仍为 32.55 ms，
未达到推进门禁。后续分线验证中，长复用在小效应线 2/2、默认线 2/3
家族确认盈利，但无家族通过完整正负反转门禁。下一轮优先检验真实
重捕获成本造成的亏损，不在单次捕获方案上事后降低阈值。
独立进程注入通过了受控停顿检验，并在一个家族复现了真实重捕获的正负反转。
另外两个家族未过负对照；仍需跨家族确认后才启动 LLM 对照。
[前瞻复验](CUDA_GRAPH_INGRESS_REPLICATION.md) 的四个新家族均通过两轮
负对照、长复用均盈利，但三个家族的短复用违反完成 P99 门槛。
可部署但经济上亏损，与不可部署，保留为两个不同标签。
[经济负例复验](CUDA_GRAPH_INGRESS_ECONOMIC_LOSS.md) 将捕获上限冻结为
1，在两个独立留出 family 确认合规的短亏/长盈反转；现在可启动小规模
盲反馈/可见反馈机制先导，但尚无 LLM 净效用证据。
S1 如未具备受支持的真实交接执行
路径与固定 GPU 配额对照，不以代理传输作为主结论；W1 也不以工具等待模拟时间代替
真实模型续执行和状态验证。
