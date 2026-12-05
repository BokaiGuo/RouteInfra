# vLLM Paced CUDA-Graph Feedback Experiment

## 中文

### 研究问题

在同一模型、同一推理服务和同一 CUDA 编译级别下，LLM 是否能利用真实请求队列的测量反馈，改善 CUDA Graph 编排选择？实验把「有反馈是否改变决定」与「改变后是否更好」分开审计。线上策略仍由固定动作菜单和确定性验证器约束。

### 第一性原理与协议

一次编排试验只有在决策空间中同时存在值得采用和不值得采用的动作时，才有能力检验反馈价值。因此实验先校准，再用独立 shape family 验证冻结的确定性调优器，最后才在未见 family 上运行 LLM 对照。

- 固定模型：本地 `allenai/OLMo-2-0425-1B` snapshot `a1847dff35000b4271fa70afc5db10fd29fedbdf`，FP16，vLLM 0.11.0。
- 固定编译级别 3、模型长度、批处理上限、GPU 配额和请求协议；唯一执行因素是 `cudagraph_mode`：`NONE` 对 `FULL_AND_PIECEWISE`。
- Family 0（16/32/48 prompt tokens）只用于校准；family 1（40/72/104）是确定性调优器先导；family 2–3（56/88/120、80/112/144）留给最终 LLM 比较。
- 每个模式使用独立 vLLM 进程；eager/Graph 顺序跨重复轮换。probe 与确认使用不同请求内容。
- 使用真实 OpenAI-compatible HTTP API 和 open-loop paced client；到达率为 20、80、200 请求/秒，shape 频次相同但顺序分别 clustered/spread。
- SLO 在 family 0 上冻结为 250 ms；Graph 捕获成本按 vLLM 整秒日志精度保守计费：日志显示 0 秒时按 1 秒上界处理。
- 确定性调优器先在 family 1 的独立进程确认上验证；只有存在盈利和不盈利的确认状态才继续。先导通过后，LLM 在 family 2–3 同一父状态、相同候选菜单、相同测量证据下配对比较：blind arm 看不到 probe 数值，feedback arm 可以看到。确认数据不进入提示。
- 所有请求检查 HTTP 成功、服务端 prompt token 数与目标长度一致、completion 恰为一个 token。

### 本机实跑结果

运行目录：`benchmark_results/vllm-paced-graph-feedback-20261204-v3/`。其中 `protocol.json`、逐请求 JSON、server 日志、决策 JSON、先导审计和 `summary.json` 保留机器可读证据。实验共执行 3,888 个 HTTP 请求；全部成功，prompt 长度与单 token completion 校验全部通过。

最终留出确认共收集 eager 与 Graph 各 648 个请求。合并样本的 scheduled-arrival-to-response 平均值分别为 18.45 ms 和 19.69 ms；经验 P99 分别为 52.06 ms 和 55.80 ms。聚合值描述本机这批 trace，不是独立工作负载统计推断。

先导门通过，但也揭示了确定性调优器的局限：family 1 的 18 个「场景×重复」独立确认中，11 次 Graph 选择与确认结果一致，3 次错误选择 Graph，4 次漏掉确认后盈利的 Graph。更重要的是，按场景 ID 看，5 个场景至少一次盈利、5 个至少一次不盈利，其中 4 个场景同时出现正负结果。这说明 3 次重复下场景分类很不稳定；先导门只证明观察到正、负结果，不足以证明存在可复现的决策边界。

最终留出集含 12 个场景、3 次重复，共 36 对 blind/feedback 决策：

| 策略 | Graph 选择 | 确认后盈利 Graph | 错误 Graph | 漏掉盈利机会 |
| --- | ---: | ---: | ---: | ---: |
| 无反馈 LLM | 0/36 | 0 | 0 | 17 |
| 有反馈 LLM | 36/36 | 17 | 19 | 0 |
| 冻结确定性调优器 | 16/36 | 5 | 11 | 12 |

盲组与反馈组的 Ollama prompt token 数 36/36 完全配平。反馈使 36/36 个决定改变，具体表现为从一律保留 eager 变成一律选择 Graph；但它没有学会按证据止损。确认后 Graph 的反馈组平均单请求延迟节省为 **−1.237 ms**，按预设 100,000 次寿命外推并扣除 Graph 捕获成本后，平均 projected service net 为 **−124.72 秒/场景**。blind 组保留 eager，服务收益记为 0。确定性调优器也有正负结果混杂：平均 projected service net **−46.75 秒/场景**，16 次 Graph 中仅 5 次确认盈利。

这里的 projected service net 是延迟差乘固定复用次数再扣 Graph 捕获的外推值，不是整批 serving trace 实际节省的墙钟时间。其区间跨越盈亏边界的状态对测量噪声很敏感。

### 审计解释与限制

1. **反馈改变了动作，不等于反馈改善了搜索。** 在本设置里，feedback LLM 对任意测量都采取 Graph，出现 19/36 次确认后不盈利的选择；结果不支持“LLM 已能基于实测反馈判断何时采用 Graph”。
2. **确定性调优器先导通过是弱门槛。** 它验证了有正负机会，但 18 次中 7 次分类错误；本实验没有显示它是可靠、可直接上线的基线。
3. **成本口径必须区分。** summary 中 `mean_cost_adjusted_net_s` 把 probe、独立确认和 LLM 调用墙钟都按 1:1 从外推服务收益扣除；确认进程是研究评估开销，不是每次线上部署都必需的动作。因此该值只能叫“study-cost-adjusted”，不能当作策略线上净收益。未来比较应分列 (a) 服务收益，(b) 在线决策/探测成本，(c) 仅研究用途的确认成本。
4. **P99 样本不足以作稳定尾延迟结论。** 每场景每次确认只有 18 个请求，经验 P99 实际接近样本最大值；合并后每模式 648 个请求的 P99 也只描述这批合成 trace。250 ms 门槛远高于本轮约 52–56 ms 的合并 P99，未形成有辨别力的尾延迟门禁。不能据此宣称生产 P99 改善。
5. 这是单 GPU、单本地模型、单 vLLM 版本、localhost 合成 prompt-length trace 的实验；没有接入 vLLM 生产流量、真实多租户 trace 或线上请求混合。
6. 本轮确定性与 LLM 策略选择的是已经给定的 eager/Graph 二选一，未测试 LLM 发明新执行动作的能力。

### 结论与下一步

本轮完成了真实 paced API 队列、独立进程、校准/先导/留出分割，以及盲反馈与可见反馈的等 token 配对实验。结果的明确负结论是：在当前提示、候选菜单和噪声水平下，可见测量让模型更愿意启用 Graph，却没有带来正的留出服务净收益。

下一轮应先扩大每个 trace 状态的独立请求数和重复配对数，建立能区分 shape 复用顺序效应与时钟/噪声效应的确认区间；将状态按完整 trace family 作统计单位；重做确定性基线的前瞻校准，并在分析中拆分服务收益、probe 成本、LLM 成本与 research-only confirmation 成本。只有基线在冻结测试上稳定区分盈利和非盈利动作后，再扩到更多模型或真实 serving trace。

## English

### Question and protocol

Does measured request-queue feedback help an LLM choose CUDA-Graph execution for a real inference server? The experiment separates whether feedback changes a decision from whether that change improves held-out outcomes.

It fixes a local OLMo-2 1B checkpoint, vLLM 0.11.0, FP16, compile level 3, server limits, and request protocol. The sole execution factor is CUDA Graph mode (`NONE` versus `FULL_AND_PIECEWISE`). Each arm runs in fresh vLLM processes. An open-loop client sends real OpenAI-compatible HTTP requests at 20/80/200 requests per second. Shape marginals are matched while order is clustered or spread. Family 0 calibrates the SLO, family 1 validates the deterministic tuner, and families 2–3 are reserved for the LLM comparison. Probe and confirmation use distinct prompts.

The frozen SLO is 250 ms. CUDA Graph capture cost is conservatively charged as one second when vLLM's whole-second log reports zero. The deterministic pilot must exhibit both profitable and unprofitable confirmed outcomes before LLM calls proceed. Blind and feedback LLM calls are paired with exactly matched Ollama prompt-token counts.

### Results

Run artifacts are in `benchmark_results/vllm-paced-graph-feedback-20261204-v3/`. All 3,888 HTTP requests succeeded and passed server-side prompt-token and one-token completion checks.

The independent pilot passed the discriminative-action gate, but the deterministic rule agreed with confirmation in only 11/18 repeated states: it made 3 false Graph selections and missed 4 confirmed profitable Graph opportunities.

Final confirmations included 648 requests per mode. Pooled scheduled-arrival-to-response means were 18.45 ms for eager and 19.69 ms for Graph; pooled empirical P99s were 52.06 ms and 55.80 ms. These describe this local synthetic trace only. Four of the six pilot scenario IDs changed profitability sign across the three repetitions, showing that the apparent decision boundary was noisy rather than stable.

On the untouched final families, 36 paired decisions were collected:

| Policy | Graph selected | Confirmed profitable Graph | False Graph | Missed profitable opportunity |
| --- | ---: | ---: | ---: | ---: |
| Blind LLM | 0/36 | 0 | 0 | 17 |
| Feedback LLM | 36/36 | 17 | 19 | 0 |
| Frozen deterministic tuner | 16/36 | 5 | 11 | 12 |

The blind and feedback prompt lengths matched in all 36 pairs. Feedback changed every action, but the model selected Graph in every case. Its confirmed mean per-request saving was **−1.237 ms**; projected over 100,000 requests and less conservative capture cost, this is **−124.72 seconds per scenario** on average. The deterministic policy's corresponding average projected service net was **−46.75 seconds per scenario**.

### Interpretation

The result does not support the claim that this LLM learned when to enable CUDA Graph from measured feedback. It reacted to the evidence by always choosing Graph, including 19/36 unprofitable confirmations. The deterministic tuner also remains unreliable on the pilot and is not a deployment-ready baseline.

The summary's `mean_cost_adjusted_net_s` additionally subtracts probe and independent confirmation wall time 1:1. Confirmation is research-only overhead, so that metric is not an online policy net benefit; future reports must split service benefit, online probe/decision cost, and research-only confirmation cost.

Each confirmation state has only 18 requests, making its empirical P99 close to the sample maximum; even the pooled per-mode P99 comes from only 648 synthetic requests. The 250 ms SLO was not a discriminative tail-latency gate. This is a one-GPU localhost experiment with synthetic prompt-length traces, not a production serving result or multi-tenant evaluation.

### Takeaway

This is a completed negative result for the current decision interface and workload: visible measurements changed the LLM's choice but did not produce positive held-out service net benefit. The next experiment should increase independent requests and paired repetitions, improve prospective deterministic calibration, analyze at the whole-trace-family level, and report service, probe, model, and research-confirmation costs separately before expanding to more models or real serving traces.
