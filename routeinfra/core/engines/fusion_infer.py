# SPDX-License-Identifier: Apache-2.0
"""FusionInfer 引擎适配 - 统一推理框架。"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Sequence

import torch

from routeinfra.core.data import InferenceRequest
from routeinfra.core.runtime_metrics import RequestRunMetrics
from .base import EngineAdapter, EngineRunResult
from .registry import register_engine

logger = logging.getLogger(__name__)


@register_engine("fusion_infer")
class FusionInferEngine(EngineAdapter):
    """FusionInfer 引擎，使用 KVStoreAdapter 统一 KV 缓存后端。"""

    engine_name = "fusion_infer"

    def _allow_dummy_fallback(self) -> bool:
        extra = getattr(self.config, "extra", None) or {}
        return bool(extra.get("allow_dummy_fallback", False))

    def _is_mock_remote_endpoint(self, endpoint: str) -> bool:
        return str(endpoint or "").startswith("mock://")

    def _create_local_kv_cache(self):
        """创建本地 KV 缓存，子类可覆盖。"""
        extra = getattr(self.config, "extra", None) or {}
        cache_policy = str(extra.get("cache_policy", "local_inmemory")).lower()
        if cache_policy in {"local_radix", "radix", "radix_tree"}:
            from routeinfra.fusion_infer.kv_controller.radix_tree_cache import (
                RadixTreeKVCacheAdapter,
            )
            return RadixTreeKVCacheAdapter(
                block_size=int(extra.get("radix_block_size", 16))
            )
        if cache_policy in {"local_paged", "paged"} or extra.get("use_paged_kv"):
            from routeinfra.fusion_infer.kv_controller.paged_kv_cache import (
                PagedKVCacheAdapter,
            )
            return PagedKVCacheAdapter(
                num_blocks=int(extra.get("paged_kv_num_blocks", 512)),
                block_size=int(extra.get("paged_kv_block_size", 16)),
                num_layers=int(extra.get("paged_kv_num_layers", 32)),
                num_kv_heads=int(extra.get("paged_kv_num_kv_heads", 8)),
                head_size=int(extra.get("paged_kv_head_size", 128)),
            )
        use_kv = extra.get("use_kv_cache_native", False) or extra.get("use_flexkv_native", False)
        if use_kv or cache_policy in {"local_native", "native"}:
            from routeinfra.native.kv_cache import KVCacheNativeAdapter
            max_entries = int(extra.get("kv_cache_max_entries", 0) or extra.get("flexkv_max_entries", 0))
            max_gpu = int(extra.get("kv_cache_max_gpu_blocks", 0) or extra.get("flexkv_max_gpu_blocks", 0)) or (max_entries * 8 if max_entries else 0)
            max_cpu = int(extra.get("kv_cache_max_cpu_blocks", 0) or extra.get("flexkv_max_cpu_blocks", 0)) or (max_entries * 4 if max_entries else 0)
            return KVCacheNativeAdapter(
                block_size=int(extra.get("kv_cache_block_size", 16) or extra.get("flexkv_block_size", 16)),
                max_gpu_blocks=max_gpu,
                max_cpu_blocks=max_cpu,
                max_ssd_blocks=int(extra.get("kv_cache_max_ssd_blocks", 0) or extra.get("flexkv_max_ssd_blocks", 0)),
                evict_ratio=float(extra.get("kv_cache_evict_ratio", 0.1) or extra.get("flexkv_evict_ratio", 0.1)),
                evict_start_threshold=float(extra.get("kv_cache_evict_start_threshold", 0.9) or extra.get("flexkv_evict_start_threshold", 0.9)),
                hit_reward_seconds=int(extra.get("kv_cache_hit_reward_seconds", 0) or extra.get("flexkv_hit_reward_seconds", 0)),
                ssd_dir=extra.get("kv_cache_ssd_dir") or extra.get("flexkv_ssd_dir") or None,
                device=extra.get("kv_cache_device") or extra.get("flexkv_device") or self.config.device or "cuda",
                redis_url=extra.get("kv_cache_redis_url") or extra.get("flexkv_redis_url") or None,
                redis_namespace=extra.get("kv_cache_redis_namespace", "default") or extra.get("flexkv_redis_namespace", "default"),
                redis_ttl_seconds=int(extra.get("kv_cache_redis_ttl_seconds", 3600) or extra.get("flexkv_redis_ttl_seconds", 3600)),
                redis_password=extra.get("kv_cache_redis_password") or extra.get("flexkv_redis_password") or None,
                redis_publish_on_populate=extra.get("kv_cache_redis_publish_on_populate", extra.get("flexkv_redis_publish_on_populate", True)),
                node_id=int(extra.get("kv_cache_node_id", 0) or extra.get("flexkv_node_id", 0)),
            )
        from routeinfra.fusion_infer.kv_controller.in_memory_cache import InMemoryKVCacheAdapter
        return InMemoryKVCacheAdapter()

    def __init__(self, config):
        super().__init__(config)
        self._engine = None

    def load_tokenizer(self) -> None:
        tokenizer_path = self.config.tokenizer_path or self.config.model_path
        try:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_path,
                trust_remote_code=self.config.trust_remote_code,
            )
        except Exception as e:
            if self._allow_dummy_fallback():
                logger.warning("Tokenizer 加载失败 (path=%s)，回退到 dummy 模式: %s", tokenizer_path, e)
                self.tokenizer = None
                return
            raise RuntimeError(
                f"Tokenizer 加载失败: path={tokenizer_path}; 如需显式允许 dummy fallback，请设置 extra.allow_dummy_fallback=true"
            ) from e

    def load_model(self) -> None:
        from routeinfra.fusion_infer.engine import FusionEngine, FusionEngineConfig
        from routeinfra.fusion_infer.kv_controller import RemoteKVAdapter

        model_path = self.config.model_path
        model_id = Path(model_path).name if model_path else "default"

        device = self.config.device or "cuda"
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        extra = self.config.extra or {}
        tokenize_workers = int(extra.get("tokenize_max_workers", 2))
        tokenize_workers = max(0, min(tokenize_workers, 8))
        eng_config = FusionEngineConfig(
            model_id=model_id,
            device=device,
            trust_remote_code=self.config.trust_remote_code,
            dtype=self.config.dtype or "float16",
            use_compile=getattr(self.config, "use_compile", False),
            use_amp=getattr(self.config, "use_amp", True),
            compile_backend=getattr(self.config, "compile_backend", "inductor"),
            compile_mode=getattr(self.config, "compile_mode", "default"),
            attn_implementation=getattr(self.config, "attn_implementation", "sdpa"),
            prefetch_min_tokens=int(extra.get("prefetch_min_tokens", 32)),
            use_pin_memory_input=extra.get("use_pin_memory_input", True),
            tokenize_max_workers=tokenize_workers,
        )

        kvstore = None
        remote_kv_endpoint = extra.get("remote_kv_endpoint") or extra.get("flexkv_endpoint") or ""
        remote_kv_model_config = extra.get("remote_kv_model_config") or extra.get("flexkv_model_config")
        remote_kv_required = bool(remote_kv_endpoint) and not self._is_mock_remote_endpoint(remote_kv_endpoint)
        use_in_memory = extra.get("use_in_memory_kv_cache", True)  # 默认启用，便于 decode-only 加速

        if use_in_memory:
            local_cache = self._create_local_kv_cache()
            if not remote_kv_endpoint:
                kvstore = local_cache
            else:
                if remote_kv_required and not remote_kv_model_config:
                    raise RuntimeError(
                        "真实远程 KV 路径缺少 remote_kv_model_config/flexkv_model_config；"
                        "请提供 num_layers / num_kv_heads / head_size 等模型布局参数"
                    )
                # 有远程 KV 时用混合：远程优先，get_past_key_values 回退到本地
                remote_kv = RemoteKVAdapter(
                    endpoint=remote_kv_endpoint,
                    stub_mode=False,
                    model_config=remote_kv_model_config,
                    dp_client_id=int(extra.get("dp_client_id", 0)),
                )
                if remote_kv.stub_mode:
                    if remote_kv_required:
                        raise RuntimeError(
                            f"远程 KV 初始化失败并进入 stub 模式: endpoint={remote_kv_endpoint}"
                        )
                    kvstore = local_cache
                    logger.info("远程 KV stub 模式，使用 InMemoryKVCache")
                else:
                    from routeinfra.fusion_infer.kv_controller.hybrid import (
                        HybridKVStoreAdapter,
                    )
                    use_put_back = extra.get("use_remote_kv_put_back", extra.get("use_flexkv_put_back", True))
                    kvstore = HybridKVStoreAdapter(
                        flexkv=remote_kv,
                        local_cache=local_cache,
                        use_put_back=use_put_back,
                    )
        elif remote_kv_endpoint:
            if remote_kv_required and not remote_kv_model_config:
                raise RuntimeError(
                    "真实远程 KV 路径缺少 remote_kv_model_config/flexkv_model_config；"
                    "请提供 num_layers / num_kv_heads / head_size 等模型布局参数"
                )
            kvstore = RemoteKVAdapter(
                endpoint=remote_kv_endpoint,
                stub_mode=False,
                model_config=remote_kv_model_config,
                dp_client_id=int(extra.get("dp_client_id", 0)),
            )
            if kvstore.stub_mode and remote_kv_required:
                raise RuntimeError(
                    f"远程 KV 初始化失败并进入 stub 模式: endpoint={remote_kv_endpoint}"
                )

        model = None
        tokenizer = self.tokenizer
        try:
            from transformers import AutoModelForCausalLM
            from routeinfra.core.optimization import resolve_attn_implementation

            dtype = getattr(torch, self.config.dtype or "float16", torch.float16)
            tp_size = getattr(self.config, "tensor_parallel_size", 1) or 1
            pp_size = getattr(self.config, "pipeline_parallel_size", 1) or 1
            cpu_offload_gb = max(0, int(getattr(self.config, "cpu_offload_gb", 0) or 0))
            use_multi_gpu = torch.cuda.is_available() and (tp_size > 1 or pp_size > 1)
            use_cpu_offload = torch.cuda.is_available() and cpu_offload_gb > 0
            device_map = "auto" if (use_multi_gpu or use_cpu_offload) else None

            attn_impl = resolve_attn_implementation(
                eng_config.attn_implementation, eng_config.device
            )
            load_kw = {
                "torch_dtype": dtype,
                "trust_remote_code": eng_config.trust_remote_code,
            }
            if device_map:
                load_kw["device_map"] = device_map
                load_kw["low_cpu_mem_usage"] = True
                if use_cpu_offload:
                    gpu_util = getattr(self.config, "gpu_memory_utilization", 0.8) or 0.8
                    total_gpu = torch.cuda.get_device_properties(0).total_memory
                    gpu_gb = max(1, int(total_gpu * gpu_util / (1024 ** 3)))
                    load_kw["max_memory"] = {0: f"{gpu_gb}GiB", "cpu": f"{cpu_offload_gb}GiB"}
                    logger.info("CPU offload 启用: GPU %dGiB, CPU %dGiB", gpu_gb, cpu_offload_gb)
            if attn_impl is not None:
                load_kw["attn_implementation"] = attn_impl
            try:
                model = AutoModelForCausalLM.from_pretrained(model_path, **load_kw)
            except Exception as e:
                if "attn_implementation" in load_kw:
                    logger.warning("attn_implementation=%s 加载失败，回退到 sdpa: %s", attn_impl, e)
                    load_kw = {k: v for k, v in load_kw.items() if k != "attn_implementation"}
                    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kw)
                else:
                    raise
            if not device_map:
                model = model.to(eng_config.device)
            if eng_config.use_compile and not getattr(self.config, "enforce_eager", False):
                try:
                    from routeinfra.core.optimization import optimize_model
                    from routeinfra.core.optimization.graph import GraphOptimizationConfig
                    cfg = GraphOptimizationConfig(
                        use_compile=True,
                        compile_backend=eng_config.compile_backend,
                        compile_mode=eng_config.compile_mode,
                    )
                    model = optimize_model(model, cfg)
                except Exception as e:
                    logger.warning("图优化跳过: %s", e)
        except Exception as e:
            if self._allow_dummy_fallback():
                logger.warning("模型加载失败，将使用 FusionEngine 内置 dummy 模式: %s", e)
                model = None
            else:
                raise RuntimeError(
                    f"模型加载失败: path={model_path}; 如需显式允许 dummy fallback，请设置 extra.allow_dummy_fallback=true"
                ) from e

        self._engine = FusionEngine(
            config=eng_config,
            tokenizer=tokenizer,
            model=model,
            kvstore=kvstore,
        )

    def warmup_kv_cache(self, prefix_texts: List[str]) -> int:
        """
        预填充 KV 缓存（需 use_in_memory_kv_cache）。应在 load_model 后、generate 前调用。
        """
        if self._engine is None:
            self.load_model()
        return self._engine.warmup_cache(prefix_texts)

    def create_async_server(self, manage_engine_lifecycle: bool = True):
        """Create a background async serving server with live cancel handles."""
        from routeinfra.runtime import AsyncFusionInferServer

        return AsyncFusionInferServer(
            engine=self,
            manage_engine_lifecycle=manage_engine_lifecycle,
        )

    def _should_use_continuous_batching(
        self,
        requests: Sequence[InferenceRequest],
    ) -> bool:
        extra = getattr(self.config, "extra", None) or {}
        if extra.get("serving_mode", "continuous") != "continuous":
            return False
        if len(requests) <= 1:
            return False
        if self._engine is None:
            return False
        if getattr(self._engine, "model", None) is None or getattr(self._engine, "tokenizer", None) is None:
            return False
        remote_kv_endpoint = extra.get("remote_kv_endpoint") or extra.get("flexkv_endpoint")
        if remote_kv_endpoint:
            return False
        return True

    def _should_use_hybrid_serving_runtime(
        self,
        requests: Sequence[InferenceRequest],
    ) -> bool:
        del requests
        extra = getattr(self.config, "extra", None) or {}
        remote_kv_endpoint = extra.get("remote_kv_endpoint") or extra.get("flexkv_endpoint")
        if not remote_kv_endpoint:
            return False
        if self._engine is None:
            return False
        if getattr(self._engine, "model", None) is None or getattr(self._engine, "tokenizer", None) is None:
            return False
        return True

    def _estimate_continuous_num_blocks(
        self,
        requests: Sequence[InferenceRequest],
        block_size: int,
        max_tokens_cap: int,
    ) -> int:
        extra = getattr(self.config, "extra", None) or {}
        configured = int(extra.get("continuous_num_blocks", 0) or 0)
        if configured > 0:
            return configured
        total_tokens = 0
        for req in requests:
            total_tokens += max(1, req.input_len)
            total_tokens += min(req.output_len, max_tokens_cap)
        total_tokens = max(total_tokens, len(requests) * block_size * 2)
        return max(64, (total_tokens + block_size - 1) // block_size + len(requests) * 2)

    def _generate_with_continuous_batching(
        self,
        requests: Sequence[InferenceRequest],
        max_tokens_cap: int,
    ) -> EngineRunResult:
        from routeinfra.native.pipeline.prefill_decode import PrefillDecodeEngine

        engine = self._engine
        extra = getattr(self.config, "extra", None) or {}
        block_size = int(extra.get("paged_kv_block_size", 16) or 16)
        num_blocks = self._estimate_continuous_num_blocks(
            requests=requests,
            block_size=block_size,
            max_tokens_cap=max_tokens_cap,
        )
        max_prefill_tokens = int(extra.get("continuous_max_prefill_tokens", 8192))
        max_decode_batch = int(
            extra.get("continuous_max_decode_batch_size", max(self.config.batch_size or 1, len(requests)))
        )
        pipeline = PrefillDecodeEngine(
            model=engine.model,
            tokenizer=engine.tokenizer,
            device=engine.config.device,
            max_prefill_tokens=max_prefill_tokens,
            max_decode_batch=max_decode_batch,
            num_blocks=num_blocks,
            block_size=block_size,
        )

        if torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except RuntimeError:
                pass

        start = time.perf_counter()
        request_order: List[str] = []
        output_cap_by_id = {}
        for idx, req in enumerate(requests):
            request_id = req.request_id or f"fusion-{idx:05d}"
            req.request_id = request_id
            request_order.append(request_id)
            output_cap_by_id[request_id] = min(req.output_len, max_tokens_cap)
            pipeline.add_request(
                request_id=request_id,
                prompt=req.prompt,
                max_new_tokens=output_cap_by_id[request_id],
                enqueue_ts=start,
            )
        results = pipeline.run_to_completion()
        elapsed = time.perf_counter() - start

        result_by_id = {item.request_id: item for item in results}
        ordered_results = [result_by_id[rid] for rid in request_order if rid in result_by_id]
        peak_gpu_gb = None
        if torch.cuda.is_available():
            try:
                peak_gpu_gb = torch.cuda.max_memory_allocated() / float(1024 ** 3)
            except RuntimeError:
                peak_gpu_gb = None

        metadata = {
            "framework": self.engine_name,
            "execution_mode": "continuous_batching",
            "cache_policy": extra.get("cache_policy", "local_paged"),
            "schedule_policy": extra.get("schedule_policy", "length_asc"),
            "preset_name": extra.get("preset_name", "research"),
            "num_blocks": num_blocks,
            "block_size": block_size,
            "max_prefill_tokens": max_prefill_tokens,
            "max_decode_batch_size": max_decode_batch,
        }

        memory_usage = {}
        if peak_gpu_gb is not None:
            memory_usage["peak_gpu_gb"] = peak_gpu_gb

        return EngineRunResult(
            elapsed_time=elapsed,
            input_tokens=[item.prompt_tokens for item in ordered_results],
            output_tokens=[item.completion_tokens for item in ordered_results],
            outputs=[item.text for item in ordered_results],
            memory_usage=memory_usage or None,
            metadata=metadata,
            request_metrics=pipeline.request_metrics(),
        )

    def _generate_with_hybrid_serving_runtime(
        self,
        requests: Sequence[InferenceRequest],
        max_tokens_cap: int,
    ) -> EngineRunResult:
        from routeinfra.runtime import ServingQueueManager, ServingRequestState

        engine = self._engine
        extra = getattr(self.config, "extra", None) or {}
        max_queue_size = int(
            extra.get(
                "hybrid_max_queue_size",
                extra.get("max_queue_size", max(len(requests), self.config.batch_size or 1)),
            )
        )
        queue = ServingQueueManager(max_queue_size=max_queue_size)
        start = time.perf_counter()
        queue.enqueue_many(requests, enqueue_ts=start)

        if torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except RuntimeError:
                pass

        outputs: List[str] = []
        input_tokens: List[int] = []
        output_tokens: List[int] = []
        batch_size = max(1, int(self.config.batch_size or 1))
        failed = 0
        dummy_result_seen = False
        dummy_reasons: List[str] = []

        while queue.has_pending():
            admitted = queue.admit_next_batch(batch_size, now=time.perf_counter())
            if not admitted:
                break
            for context in admitted:
                now = time.perf_counter()
                if context.timed_out(now):
                    queue.mark_timed_out(context, reason="timeout_before_run", now=now)
                    continue
                queue.mark_running(context, now=now)
                if context.timed_out(now):
                    queue.mark_timed_out(context, reason="timeout_at_start", now=now)
                    continue
                scope = str(context.request.metadata.get("scope", "")) if context.request.metadata else ""
                sampling = {
                    "temperature": self.config.temperature or 0.7,
                    "top_p": self.config.top_p or 0.9,
                    "max_tokens": min(context.request.output_len, max_tokens_cap),
                }
                matched_tokens = 0
                try:
                    result = engine.generate(context.request.prompt, sampling, scope=scope or "default")
                    finished_ts = time.perf_counter()
                    if context.timed_out(finished_ts):
                        queue.mark_timed_out(context, reason="timeout_after_generate", now=finished_ts)
                        continue
                    if result.completion_tokens > 0:
                        queue.mark_first_token(context, now=finished_ts)
                    queue.mark_finished(
                        context,
                        prompt_tokens=result.prompt_tokens,
                        completion_tokens=result.completion_tokens,
                        finish_reason=result.finish_reason,
                        cache_hit_tokens=int(result.metadata.get("kv_effective_cache_hit_tokens", matched_tokens or 0)),
                        matched_tokens=int(result.metadata.get("kv_matched_tokens", matched_tokens or 0)),
                        prefetch_attempted=bool(result.metadata.get("kv_prefetch_attempted", matched_tokens > 0)),
                        prefetch_timeout=bool(result.metadata.get("kv_prefetch_timeout", False)),
                        result_metadata=dict(result.metadata),
                        now=finished_ts,
                    )
                    outputs.append(result.text)
                    input_tokens.append(result.prompt_tokens)
                    output_tokens.append(result.completion_tokens)
                    if result.metadata.get("dummy_result"):
                        dummy_result_seen = True
                        reason = str(result.metadata.get("dummy_reason") or "unknown")
                        if reason not in dummy_reasons:
                            dummy_reasons.append(reason)
                except Exception as exc:
                    queue.mark_failed(context, exc, now=time.perf_counter())
                    failed += 1

        request_metrics = queue.metrics()
        rejected = len([m for m in request_metrics if m.scheduler_state == ServingRequestState.REJECTED.value])
        cancelled = len([m for m in request_metrics if m.scheduler_state == ServingRequestState.CANCELLED.value])
        timed_out = len([m for m in request_metrics if m.scheduler_state == ServingRequestState.TIMED_OUT.value])

        peak_gpu_gb = None
        if torch.cuda.is_available():
            try:
                peak_gpu_gb = torch.cuda.max_memory_allocated() / float(1024 ** 3)
            except RuntimeError:
                peak_gpu_gb = None

        memory_usage = {}
        if peak_gpu_gb is not None:
            memory_usage["peak_gpu_gb"] = peak_gpu_gb

        elapsed = time.perf_counter() - start
        return EngineRunResult(
            elapsed_time=elapsed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            outputs=outputs,
            memory_usage=memory_usage or None,
            metadata={
                "framework": self.engine_name,
                "execution_mode": "hybrid_serving_runtime",
                "cache_policy": extra.get("cache_policy", "local_native"),
                "schedule_policy": extra.get("schedule_policy", "length_asc"),
                "preset_name": extra.get("preset_name", "remote_hybrid"),
                "max_queue_size": max_queue_size,
                "batch_size": batch_size,
                "rejected_requests": rejected,
                "cancelled_requests": cancelled,
                "timed_out_requests": timed_out,
                "failed_requests": failed,
                "dummy_result": dummy_result_seen,
                "dummy_result_reasons": dummy_reasons,
            },
            request_metrics=request_metrics,
        )

    def generate(self, requests: Sequence[InferenceRequest]) -> EngineRunResult:
        # 单一最优配置：length_asc + InMemory KV + prefetch + parallel tokenize
        schedule_policy = (self.config.extra or {}).get("schedule_policy", "length_asc")
        if schedule_policy != "fifo":
            from routeinfra.fusion_infer.scheduling import schedule_requests
            requests = list(schedule_requests(requests, policy=schedule_policy))

        if self._engine is None:
            self.load_model()
        engine = self._engine
        batch_size = getattr(self.config, "batch_size", 1) or 1
        use_prefetch = batch_size > 1  # 批量时默认启用 prefetch

        input_tokens: List[int] = []
        output_tokens: List[int] = []
        outputs: List[str] = []
        request_metrics: List[RequestRunMetrics] = []
        dummy_result_seen = False
        dummy_reasons: List[str] = []

        max_tokens_cap = self.config.max_new_tokens or 128
        base_sampling = {
            "temperature": self.config.temperature or 0.7,
            "top_p": self.config.top_p or 0.9,
        }

        start = time.perf_counter()
        if self._should_use_continuous_batching(requests):
            return self._generate_with_continuous_batching(
                requests=requests,
                max_tokens_cap=max_tokens_cap,
            )
        if self._should_use_hybrid_serving_runtime(requests):
            return self._generate_with_hybrid_serving_runtime(
                requests=requests,
                max_tokens_cap=max_tokens_cap,
            )
        if batch_size <= 1:
            for idx, req in enumerate(requests):
                req_start = time.perf_counter()
                sampling = {
                    **base_sampling,
                    "max_tokens": min(req.output_len, max_tokens_cap),
                }
                scope = str(req.metadata.get("scope", "")) if req.metadata else ""
                result = engine.generate(req.prompt, sampling, scope=scope or "default")
                req_elapsed_ms = (time.perf_counter() - req_start) * 1000.0
                outputs.append(result.text)
                input_tokens.append(result.prompt_tokens)
                output_tokens.append(result.completion_tokens)
                if result.metadata.get("dummy_result"):
                    dummy_result_seen = True
                    reason = str(result.metadata.get("dummy_reason") or "unknown")
                    if reason not in dummy_reasons:
                        dummy_reasons.append(reason)
                request_metrics.append(
                    RequestRunMetrics(
                        request_id=req.request_id or f"fusion-{idx:05d}",
                        admission_delay_ms=0.0,
                        queue_latency_ms=0.0,
                        ttft_ms=req_elapsed_ms,
                        tpot_ms=(
                            req_elapsed_ms / max(1, result.completion_tokens)
                            if result.completion_tokens > 0
                            else None
                        ),
                        run_latency_ms=req_elapsed_ms,
                        latency_ms=req_elapsed_ms,
                        prompt_tokens=result.prompt_tokens,
                        completion_tokens=result.completion_tokens,
                        finish_reason=result.finish_reason,
                        cache_hit_tokens=int(result.metadata.get("kv_effective_cache_hit_tokens", 0)),
                        scheduler_state="prefetch",
                        matched_tokens=int(result.metadata.get("kv_matched_tokens", 0)),
                        effective_cache_hit_tokens=int(result.metadata.get("kv_effective_cache_hit_tokens", 0)),
                        prefetch_attempted=bool(result.metadata.get("kv_prefetch_attempted", False)),
                        prefetch_timeout=bool(result.metadata.get("kv_prefetch_timeout", False)),
                        scheduler_state_reason=result.finish_reason,
                    )
                )
        elif use_prefetch:
            from routeinfra.fusion_infer.prefetch import create_batch_prefetch_iterator, batch_tokenize_parallel
            from routeinfra.fusion_infer.transfer import prepare_inputs_for_device
            prompts_list = [req.prompt for req in requests]
            extra = getattr(self.config, "extra", None) or {}
            tok_workers = max(1, int(extra.get("tokenize_max_workers", 2)))
            prefetch_depth = int(extra.get("heterogeneous_prefetch_depth", 1))

            def tokenize_fn(prompts):
                if tok_workers > 1 and len(prompts) > 1:
                    return batch_tokenize_parallel(
                        engine.tokenizer, prompts,
                        max_workers=tok_workers, padding=True, truncation=True, return_tensors="pt",
                    )
                return engine.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)

            use_pin = extra.get("use_pin_memory_input", True)
            use_non_block = extra.get("use_non_blocking_transfer", True)
            move_fn = lambda enc: prepare_inputs_for_device(
                enc, engine.config.device, pin_memory=use_pin, non_blocking=use_non_block
            )

            if prefetch_depth > 1:
                from routeinfra.core.heterogeneous import (
                    HeterogeneousConfig,
                    create_heterogeneous_prefetch_iterator,
                )
                het_cfg = HeterogeneousConfig(
                    tokenize_max_workers=tok_workers,
                    prefetch_depth=prefetch_depth,
                    use_pin_memory=use_pin,
                    use_non_blocking_transfer=use_non_block,
                )
                prefetch_iter = create_heterogeneous_prefetch_iterator(
                    prompts_list, batch_size, tokenize_fn, move_fn, config=het_cfg
                )
            else:
                prefetch_iter = create_batch_prefetch_iterator(
                    prompts_list, batch_size, tokenize_fn, move_fn, max_workers=tok_workers
                )
            idx = 0
            for _bp, enc in prefetch_iter:
                batch = list(requests[idx:idx + len(_bp)])
                idx += len(_bp)
                try:
                    batch_start = time.perf_counter()
                    br = engine.generate_batch_from_encoding(
                        enc, [min(req.output_len, max_tokens_cap) for req in batch],
                        base_sampling, enc_on_device=True,
                    )
                    batch_elapsed_ms = (time.perf_counter() - batch_start) * 1000.0
                    outputs.extend(br.outputs)
                    input_tokens.extend(br.input_tokens)
                    output_tokens.extend(br.output_tokens)
                    if br.metadata.get("dummy_result"):
                        dummy_result_seen = True
                        reason = str(br.metadata.get("dummy_reason") or "unknown")
                        if reason not in dummy_reasons:
                            dummy_reasons.append(reason)
                    for batch_idx, req in enumerate(batch):
                        completion_tokens = br.output_tokens[batch_idx]
                        request_metrics.append(
                            RequestRunMetrics(
                                request_id=req.request_id or f"fusion-{idx - len(batch) + batch_idx:05d}",
                                admission_delay_ms=0.0,
                                queue_latency_ms=0.0,
                                ttft_ms=batch_elapsed_ms,
                                tpot_ms=(
                                    batch_elapsed_ms / max(1, completion_tokens)
                                    if completion_tokens > 0
                                    else None
                                ),
                                run_latency_ms=batch_elapsed_ms,
                                latency_ms=batch_elapsed_ms,
                                prompt_tokens=br.input_tokens[batch_idx],
                                completion_tokens=completion_tokens,
                                finish_reason="stop",
                                cache_hit_tokens=0,
                                scheduler_state="prefetch_batch",
                                scheduler_state_reason="stop",
                            )
                        )
                except torch.cuda.OutOfMemoryError as e:
                    torch.cuda.empty_cache()
                    logger.warning("批量 OOM，回退逐条: %s", e)
                    for req in batch:
                        req_start = time.perf_counter()
                        r = engine.generate(req.prompt, {**base_sampling, "max_tokens": min(req.output_len, max_tokens_cap)}, scope="default")
                        req_elapsed_ms = (time.perf_counter() - req_start) * 1000.0
                        outputs.append(r.text)
                        input_tokens.append(r.prompt_tokens)
                        output_tokens.append(r.completion_tokens)
                        request_metrics.append(
                            RequestRunMetrics(
                                request_id=req.request_id or f"fusion-fallback-{len(request_metrics):05d}",
                                admission_delay_ms=0.0,
                                queue_latency_ms=0.0,
                                ttft_ms=req_elapsed_ms,
                                tpot_ms=(
                                    req_elapsed_ms / max(1, r.completion_tokens)
                                    if r.completion_tokens > 0
                                    else None
                                ),
                                run_latency_ms=req_elapsed_ms,
                                latency_ms=req_elapsed_ms,
                                prompt_tokens=r.prompt_tokens,
                                completion_tokens=r.completion_tokens,
                                finish_reason=r.finish_reason,
                                cache_hit_tokens=0,
                                scheduler_state="prefetch_fallback",
                                scheduler_state_reason=r.finish_reason,
                            )
                        )
        elapsed = time.perf_counter() - start

        return EngineRunResult(
            elapsed_time=elapsed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            outputs=outputs,
            metadata={
                "framework": self.engine_name,
                "execution_mode": "prefetch",
                "cache_policy": (self.config.extra or {}).get("cache_policy", "local_inmemory"),
                "schedule_policy": (self.config.extra or {}).get("schedule_policy", "length_asc"),
                "preset_name": (self.config.extra or {}).get("preset_name", "custom"),
                "dummy_result": dummy_result_seen,
                "dummy_result_reasons": dummy_reasons,
            },
            request_metrics=request_metrics,
        )

    def teardown(self) -> None:
        """释放资源。"""
        if self._engine is not None and getattr(self._engine, "model", None) is not None:
            del self._engine.model
            self._engine.model = None
        self._engine = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
