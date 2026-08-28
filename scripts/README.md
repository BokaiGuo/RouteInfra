# 工具脚本

- **benchmark/** - 性能测试（fusion_infer、mooncake、sglang、异构计算等）
- **unified/** - 统一推理框架脚本
- **inference/** - 推理相关（baseline、common_utils）
- **legacy/** - 遗留独立脚本（baseline_standalone）
- **parallelization/** - 并行运行工具
- **distributed/** - 分布式（Ray）相关
- **observability/** - JSONL exporter 的 report/plot 消费脚本
- `run_benchmark_safety_gates.py` - 复用型 benchmark safety gate，验证真实远程 KV 不允许 stub fallback，且 benchmark 不允许产出 dummy result
- `run_real_evidence_benchmarks.py` - 标准化 real evidence 采集入口，串起 real_remote_hybrid / real_multi_gpu / real_long_context profile
