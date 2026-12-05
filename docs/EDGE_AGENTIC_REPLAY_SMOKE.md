# Edge Agentic replay：端点兼容性实测

2026-12-05。先验证端点是否忠实执行同一条轨迹，再测编排策略；否则上下文截断、
工具等待缺失或输出预算变化都可能被误判为编排收益。

固定 MLCommons `endpoints` 提交 `b9b18d93902bc7caf415028cc4c6f14e7c206259`，
从参考数据中逐字节选取完整的 `pallets__flask-5014` 轨迹。保留上游性能 replay
和 inline checker；使用本机 Ollama `qwen2.5-coder:0.5b`，不运行 BFCL，
不执行录制的工具命令，不报告 MLPerf 成绩。

| 审计项 | v1：参考等待设置 | v2：开启录制等待 |
|---|---:|---:|
| 成功请求，轮次顺序及 ID 一致 | 27/27 | 27/27 |
| 轮间观测间隔合计（录制等待 6.661 秒） | 0.002 秒 | 6.667 秒 |
| 所有逐轮等待下界通过 | 否 | 是 |
| 第 47 轮输出（配置上限 1,024 tokens） | 40,960 | 40,960 |
| 上游 inline checker | 0.0 | 0.0 |

两轮均收到逐轮服务端 token usage，但没有独立验证 prompt token 等价；
观测到的最大 prompt token 数为 4,096，达到端点当前上下文上限。不能据此认定输入
没有被截断。短请求对照复现了输出上限不兼容：单独指定
`max_completion_tokens=4` 返回 156 token，单独指定 `max_tokens=4` 返回 4。
成功的 HTTP 状态和 runner 退出码不能替代这些检查。

运行入口为 `scripts/run_edge_agentic_replay_smoke.py`，用独立环境安装固定版本的
`inference-endpoint` 后传入 `--upstream`、`--binary`、`--model` 和 `--output`。
`--audit-only --output <run>` 可对已有产物重算审计。审计只判断请求事件、录制等待、
usage 和输出上限，不认证 prompt 等价或任务正确性。两轮产物位于
`benchmark_results/edge-agentic-replay-smoke-20261205-v1/` 和
`benchmark_results/edge-agentic-replay-smoke-20261205-v2/`；六项新增审计测试
与四项现有 vLLM 测试通过。

下一道门：使用支持输出上限且有足够上下文的端点，核验逐轮输入 token、工具消息和
inline checker，再在独立工作流上验证安全且可区分的编排动作。未启动反馈/盲反馈
对照；本轮不提供调优净收益或 XPerf 复现证据。

## 2026-12-06：更换端点

用独立 llama.cpp `b13007` CUDA 12.8 进程（RTX 5060 Ti）和本地
`qwen2.5-coder:7b` GGUF（blob SHA-256 `60e05f2100071479f596b964f89f510f057ce397ea22f2833a0cfe029bfc2463`）
重放同一条轨迹。单槽，32,768 上下文，关闭 context shift 与 reasoning，
使用模型模板。vLLM CLI 在本机因 NVML 驱动/库不匹配无法推断设备；
llama.cpp 通过 CUDA 运行。使用 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`
避免上游 runner 把本地服务别名当作远程 tokenizer 查找。

- 27/27 成功，工具等待累计观测为 6.665 秒，逐轮等待下界通过。
- 参数兼容性短测中两种上限字段分别都限制为 4 token；轨迹中最大
  输出 195 token，未超过 1,024；最大输入 12,659 token。
- 逐轮比较已发出的录制用户内容和工具结果（含顺序与调用 ID）；27/27 一致。
  对已发消息和工具定义调用独立的渲染/分词接口，27/27 输入计数与 usage
  一致。保存了重渲染的 token ID 摘要，但没有直接采集生成路径的输入 ID。
- 上游 inline 工具动作得分仍为 0.0。轨迹使用录制工具结果，不执行新生成的
  工具命令。本轮未证明任务等价、可部署正确性或净收益。

产物：`benchmark_results/edge-agentic-replay-smoke-20261206-llamacpp-offline/`，
含 `audit.json`、`prompt_audit.json` 和上游评分。新脚本
`scripts/audit_edge_agentic_llamacpp.py` 需在同一端点上运行。
下一步在固定模型端点上先校准工具动作正确性，并用独立工作流寻找
过正确性门但经济收益符号相反的动作；不把本轮两种模型/端点的墙钟差作为提速。
