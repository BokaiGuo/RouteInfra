# RouteInfra 项目推进计划 (2026-09-14)

## 当前状态总结

### ✅ 已完成的核心工作

1. **v0.3.0 已发布** (2026-09-13)
   - Phase 1-4 全部完成
   - 317/342 测试通过
   - 核心功能稳定

2. **Request Batching 已实现** (commit f4bb209)
   - Prefill 批处理完成
   - Decode 批处理完成
   - 预期性能提升 2-3x
   - ⚠️ 需要验证实际性能

3. **核心架构完善**
   - Evidence-driven routing ✅
   - Plugin system ✅
   - FusionInfer engine ✅
   - Continuous batching ✅
   - Paged KV cache ✅

### ⚠️ 待验证工作

1. **Batching 性能验证**
   - 脚本已创建: `scripts/validate_batching.py`
   - 需要运行并确认 2-3x 提升
   - 需要与 vLLM 对比

### 📋 待优化领域（基于 ISSUE_DRAFTS.md）

根据影响和优先级排序：

| # | Issue | 优先级 | 影响 | 工作量 |
|---|-------|--------|------|--------|
| 5 | Scheduler v2 Admission Control | 🔴 HIGH | 性能+稳定性 | 中 |
| 6 | Pipeline Metrics Upgrade | 🔴 HIGH | 可观测性 | 小 |
| 8 | Performance Regression Gate | 🟡 MEDIUM | 质量保证 | 中 |
| 2 | Benchmark Schema v2 | 🟡 MEDIUM | 可追溯性 | 小 |
| 3 | Add Benchmark Smoke to CI | 🟡 MEDIUM | 持续集成 | 小 |
| 4 | Stabilize Config Contract | 🟢 LOW | 开发体验 | 中 |
| 1 | Freeze Mainline Positioning | 🟢 LOW | 文档清晰度 | 小 |
| 7 | Harden Hybrid Serving Runtime | 🟢 LOW | 健壮性 | 大 |

---

## 推荐的下一步行动计划

### 第一阶段：验证与优化 (本周)

#### Action 1: 验证 Batching 性能 ⭐ **立即执行**

**为什么优先**：
- Batching 是已实现的核心功能
- 需要确认 2-3x 性能提升
- 验证脚本已就绪

**执行步骤**：
```bash
# 1. 运行验证脚本
python scripts/validate_batching.py --model Qwen/Qwen2.5-1.5B-Instruct

# 2. 运行完整 benchmark
python routeinfra/examples/benchmark.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --framework fusion_infer \
  --cases chat_short,rag_retrieval,code_gen,burst

# 3. 记录结果并与 baseline 对比
```

**预期产出**：
- 验证报告：batching 是否达到 2-3x 提升
- 性能对比：vs vLLM baseline
- 如果未达标：需要 profiling 和调优

---

#### Action 2: 实现 Pipeline Metrics Upgrade (Issue #6) ⭐

**为什么优先**：
- 小工作量，高收益
- 为性能调优提供可观测性
- 帮助诊断 batching 效率

**实现范围**：
```python
# 在 prefill_decode.py 添加指标
- prefill_batch_size_hist
- decode_batch_size_hist
- block_allocation_count
- oom_count
- queue_depth_gauge
- padding_overhead_ratio
```

**文件修改**：
- `routeinfra/native/pipeline/prefill_decode.py`
- `routeinfra/core/runtime_metrics.py`
- `routeinfra/core/observability.py`

**预期产出**：
- 详细的 pipeline 指标
- 可用于分析 batching 效率
- 测试覆盖

---

### 第二阶段：调度器升级 (下周)

#### Action 3: 实现 Scheduler v2 Admission Control (Issue #5) ⭐

**为什么重要**：
- Batching 依赖调度器收集请求
- 当前调度器缺少 token budget 控制
- 影响实际生产环境稳定性

**实现范围**：
```python
# Scheduler v2 features
- Token budget admission control
- Max inflight request limits
- Fairness / priority hooks
- Better batch collection策略
```

**文件修改**：
- `routeinfra/native/scheduler/continuous_batch.py`
- `routeinfra/native/pipeline/prefill_decode.py`

**预期产出**：
- 更智能的 batch 收集
- 防止 OOM
- 更好的吞吐/延迟平衡

---

### 第三阶段：质量保证 (2周内)

#### Action 4: 实现 Performance Regression Gate (Issue #8)

**为什么重要**：
- 保护已有性能成果
- 防止代码变更导致性能回退
- 建立持续性能监控

**实现范围**：
```python
# Regression gate
- 定义 baseline benchmark matrix
- 实现 compare helper
- 添加 CI gate（可选的阈值检查）
```

**文件修改**：
- `routeinfra/benchmark/harness.py`
- `routeinfra/examples/benchmark.py`
- 新增：`scripts/compare_benchmark.py`

---

#### Action 5: Benchmark Schema v2 + CI Smoke Test (Issue #2 + #3)

**为什么重要**：
- 提升 benchmark 结果可追溯性
- CI 覆盖 benchmark 路径
- 为 regression gate 打基础

**实现范围**：
```python
# Schema v2 fields
- schema_version: "2.0"
- run_id, generated_at
- git_commit, git_dirty, git_branch
- warmup_metadata
```

**文件修改**：
- `routeinfra/benchmark/harness.py`
- `.github/workflows/ci.yml` (添加 smoke test)

---

## 按时间线的执行计划

### Week 1 (本周 9/14-9/20)
```
Day 1-2: Action 1 - 验证 Batching 性能
Day 3-4: Action 2 - Pipeline Metrics Upgrade
Day 5:   总结本周成果，调整后续计划
```

### Week 2 (9/21-9/27)
```
Day 1-3: Action 3 - Scheduler v2 Admission Control
Day 4-5: 测试和文档
```

### Week 3 (9/28-10/4)
```
Day 1-2: Action 4 - Performance Regression Gate
Day 3-4: Action 5 - Benchmark Schema v2 + CI
Day 5:   集成测试和文档
```

---

## 优先级决策依据

### 🔴 HIGH Priority (立即执行)
- **验证 Batching**: 核心功能已实现但未验证
- **Pipeline Metrics**: 小工作量，为调优提供关键可观测性
- **Scheduler v2**: Batching 的效果依赖调度器质量

### 🟡 MEDIUM Priority (2周内)
- **Regression Gate**: 保护性能成果
- **Benchmark Schema v2**: 提升实验可追溯性
- **CI Smoke Test**: 持续集成质量

### 🟢 LOW Priority (可延后)
- **Config Contract**: 当前已够用，优先级较低
- **Mainline Positioning**: 文档整理，不影响功能
- **Hybrid Serving**: 大工作量，功能性增强

---

## 关键指标跟踪

### 性能目标
| Metric | Current | Target | Gap |
|--------|---------|--------|-----|
| Throughput (single GPU) | ~400 tok/s | 1000-1200 tok/s | 2.5-3x |
| vs vLLM | 85% | 90%+ | 5-10% |
| Batch efficiency | Unknown | 60-80% | ? |

### 质量目标
| Metric | Current | Target |
|--------|---------|--------|
| Tests passing | 317/342 | 340/342 |
| Benchmark coverage | Manual | CI automated |
| Performance tracking | Ad-hoc | Regression gate |

---

## 风险和依赖

### 风险
1. **Batching 性能未达标**
   - 缓解：详细 profiling，找出瓶颈
   - 备选：考虑 FlashAttention-2 等优化

2. **Scheduler v2 引入复杂性**
   - 缓解：充分测试，保持向后兼容
   - 备选：分阶段部署，保留 v1 fallback

### 依赖
1. Action 2 依赖 Action 1（需要知道瓶颈在哪）
2. Action 3 依赖 Action 2（需要指标来调优调度器）
3. Action 4 依赖 Action 1（需要确定 baseline）

---

## 成功标准

### 第一阶段成功（本周）
- ✅ Batching 性能验证完成
- ✅ 实际吞吐量达到 1000+ tok/s (2.5x+ 提升)
- ✅ Pipeline metrics 可用

### 第二阶段成功（下周）
- ✅ Scheduler v2 实现并通过测试
- ✅ Batch collection 效率提升
- ✅ Token budget 控制生效

### 第三阶段成功（3周内）
- ✅ Regression gate 上线
- ✅ Benchmark schema v2 + CI smoke test
- ✅ 性能稳定在 90%+ vLLM baseline

---

## 下一步具体行动

### 立即执行（今天）
```bash
# 1. 验证 batching 性能
cd /home/gbk/code/AI_Framework
python scripts/validate_batching.py --model Qwen/Qwen2.5-1.5B-Instruct

# 2. 如果通过，运行完整 benchmark
python routeinfra/examples/benchmark.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --framework fusion_infer \
  --output benchmark_results/batching_validation/

# 3. 分析结果
# - 检查 throughput 是否达到 1000+ tok/s
# - 对比 baseline (400 tok/s)
# - 确认 speedup curve (2x @ batch=4, 3x @ batch=8)
```

### 明天执行
```bash
# 开始 Pipeline Metrics Upgrade (Issue #6)
# 创建新分支
git checkout -b feature/pipeline-metrics-upgrade

# 修改文件
# - routeinfra/native/pipeline/prefill_decode.py
# - routeinfra/core/runtime_metrics.py
# - 添加测试
```

---

**状态**: 📋 计划就绪，待执行
**优先级**: 🔴 验证 Batching 性能为第一优先级
**预期时间**: 第一阶段 1 周，完整计划 3 周
**最后更新**: 2026-09-14
