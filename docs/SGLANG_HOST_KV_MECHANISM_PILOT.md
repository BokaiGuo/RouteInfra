# SGLang HiCache：真实读回机制先导

2026-12-06。这个先导只验证 [A/B/C 协议](SERVING_SAME_PARENT_PAID_PROBES.md) 中 B 的测量链：prefix 命中可能来自显存中已有的 KV，也可能需要从主机读取；只有同时观察到搬运，才可以把后者拿去校准 KV 恢复瓶颈。

固定 SGLang 0.5.3.post1、OLMo-2-0425-1B snapshot `a1847dff35000b4271fa70afc5db10fd29fedbdf`、FP16、CUDA Graph 关闭、4,096 个 device KV token 槽、16-token page、2 GB host cache、`direct` I/O 与 `write_through`。机器上已加载的 NVIDIA 模块与 NVML 用户库版本不一致；只在该实验进程将 SGLang 的容量查询换成 CUDA 实测容量，没有更新宿主驱动或替换 HiCache 实现。

重复相同 1,536-token 输入得到显存热命中；随后插入两个不同的 1,536-token 请求，对 4,096-token 池施压，再提交原输入并复测一次热命中。全部六个请求通过 1,536 输入 token 与 1 输出 token 检查；同输入的四次输出文本一致。Nsight Systems CUDA 轨迹按同主机时间关联到串行 HTTP 窗口，统计完整落入请求期间的 H→D 复制（≥4 KiB）。

| 请求 | 命中 token | H→D | 复制时长之和 | HTTP 全响应 |
|---|---:|---:|---:|---:|
| 冷请求 | 0 | 12 KiB | <0.001 ms | 107.5 ms |
| 逐出前热命中 | 1,520 | 0 | 0 ms | 25.7 ms |
| 压力后恢复 | 1,520 | 190 MiB（32 次） | 8.280 ms | 30.5 ms |
| 恢复后热命中 | 1,520 | 0 | 0 ms | 16.7 ms |

两个压力请求各观察到 12 KiB 的小量 H→D；恢复总量恰为 `1,520 × 128 KiB/token`，与该模型的 FP16 KV 池规模一致。另一次独立进程采集的 CPU 算子轨迹中，恢复窗口有 16 次 `sgl_kernel::transfer_kv_direct`，两次热命中均无；该轨迹没有 GPU 活动，不能据此报零次设备复制。复制时长是活动之和，不等同于 TTFT 的因果贡献；HTTP 列也不是 TTFT，不用于性能结论。

复算（从仓库根目录）：

```bash
d=benchmark_results/sglang-host-kv-20261206-nsys-v2
python scripts/probe_sglang_host_kv.py --audit-nsys "$d/analysis.sqlite" --receipt "$d/requests/receipt.json"
```

这是单序列机制验证，不证明请求在恢复链路上受限，也未跑 `keep / prefill / KV` 交叉矩阵、合规经济负例或盲反馈对照。下一步保留这套读回证据，在新工作流上无插桩重复整段配对：固定吞吐目标和 GPU 预算，分别改变 prefill 调度与 KV 驻留，验证最佳动作是否随根因反转；C 要用实测切换成本验证“技术上更快，经济上不回本”。
