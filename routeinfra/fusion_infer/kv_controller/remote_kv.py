# SPDX-License-Identifier: Apache-2.0
"""
远程 KV 适配器 - 对接外部 KV 服务（需安装对应包）。

支持 stub 模式（无外部服务时）与真实连接。
"""

import logging
import time
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from routeinfra.fusion_infer.kv_controller.base import (
    AsyncHandle,
    BlockSpec,
    KVStoreAdapter,
    MatchPlan,
    WaitPolicy,
    WaitResult,
)
from routeinfra.fusion_infer.kv_controller.mock_remote import (
    MockRemoteKVBehavior,
    MockRemoteKVService,
    get_or_create_mock_remote_kv_service,
    query_csv_list,
    query_flag,
    query_int,
    query_int_list,
)

logger = logging.getLogger(__name__)


def _scope_to_namespace(scope: str) -> Optional[List[str]]:
    normalized = str(scope or "").strip()
    if not normalized:
        return None
    return [normalized]


class RemoteKVAdapter(KVStoreAdapter):
    """远程 KV 适配器。Stub 模式或连接外部 KVDPClient。"""

    def __init__(
        self,
        endpoint: str = "",
        stub_mode: bool = True,
        model_config: Optional[Any] = None,
        dp_client_id: int = 0,
    ):
        self.endpoint = endpoint
        self.stub_mode = stub_mode
        self.model_config = model_config
        self.dp_client_id = dp_client_id
        self._handle_counter = 0
        self._client: Optional[Any] = None
        self._pending_handles: Dict[str, int] = {}
        self._mock_service: Optional[MockRemoteKVService] = None

        if endpoint.startswith("mock://"):
            self._init_mock_service()
        elif not stub_mode and endpoint and model_config:
            self._init_client()

    def _init_mock_service(self) -> None:
        parsed = urlparse(self.endpoint)
        raw_name = "/".join(
            item for item in [parsed.netloc.strip("/"), parsed.path.strip("/")] if item
        )
        service_name = raw_name or "default"
        query = parse_qs(parsed.query)
        model_config = self.model_config or {}
        if not isinstance(model_config, dict):
            model_config = {}
        num_layers = query_int(query, "num_layers", int(model_config.get("num_layers", 2)))
        num_kv_heads = query_int(query, "num_kv_heads", int(model_config.get("num_kv_heads", 2)))
        head_dim = query_int(query, "head_size", int(model_config.get("head_size", 64)))
        device = str(query.get("device", [model_config.get("device", "cpu")])[0])
        service = get_or_create_mock_remote_kv_service(
            service_name,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            device=device,
        )
        service.clear_behavior_sequence()
        matched_len = query_int(query, "matched_len", 0)
        effective_len = query.get("effective_len", [None])[0]
        mode = str(query.get("mode", ["miss"])[0]).strip().lower()
        mode_sequence = query_csv_list(query, "mode_sequence")
        matched_len_sequence = query_int_list(query, "matched_len_sequence")
        effective_len_sequence = query_int_list(query, "effective_len_sequence")
        ready = mode not in {"pending", "timeout"}
        timed_out = mode == "timeout" or query_flag(query, "timed_out", False)
        if mode_sequence:
            sequence_len = max(
                len(mode_sequence),
                len(matched_len_sequence),
                len(effective_len_sequence),
            )
            behaviors = []
            for idx in range(sequence_len):
                item_mode = mode_sequence[min(idx, len(mode_sequence) - 1)]
                item_matched_len = (
                    matched_len_sequence[min(idx, len(matched_len_sequence) - 1)]
                    if matched_len_sequence
                    else matched_len
                )
                item_effective_len = (
                    effective_len_sequence[min(idx, len(effective_len_sequence) - 1)]
                    if effective_len_sequence
                    else (int(effective_len) if effective_len is not None else None)
                )
                behaviors.append(
                    self._mock_behavior_from_mode(
                        mode=item_mode,
                        matched_len=item_matched_len,
                        effective_len=item_effective_len,
                        default_hit_len=query_int(query, "default_hit_len", 32),
                        tier=str(query.get("tier", ["gpu"])[0]),
                    )
                )
            service.set_behavior_sequence(behaviors)
            if behaviors:
                last = behaviors[-1]
                service.set_default_behavior(
                    matched_len=last.matched_len,
                    ready=last.ready,
                    effective_len=last.effective_len,
                    timed_out=last.timed_out,
                    tier=last.tier,
                )
        else:
            behavior = self._mock_behavior_from_mode(
                mode=mode,
                matched_len=matched_len,
                effective_len=(int(effective_len) if effective_len is not None else None),
                default_hit_len=query_int(query, "default_hit_len", 32),
                tier=str(query.get("tier", ["gpu"])[0]),
                ready=ready,
                timed_out=timed_out,
            )
            if behavior.matched_len > 0 or mode in {"pending", "timeout"}:
                service.set_default_behavior(
                    matched_len=behavior.matched_len,
                    ready=behavior.ready,
                    effective_len=behavior.effective_len,
                    timed_out=behavior.timed_out,
                    tier=behavior.tier,
                )
        self._mock_service = service
        self.stub_mode = False

    def _mock_behavior_from_mode(
        self,
        *,
        mode: str,
        matched_len: int,
        effective_len: Optional[int],
        default_hit_len: int,
        tier: str,
        ready: Optional[bool] = None,
        timed_out: Optional[bool] = None,
    ) -> MockRemoteKVBehavior:
        normalized_mode = str(mode).strip().lower()
        resolved_matched_len = max(0, int(matched_len))
        resolved_effective_len = effective_len
        resolved_ready = normalized_mode not in {"pending", "timeout"} if ready is None else bool(ready)
        resolved_timed_out = normalized_mode == "timeout" if timed_out is None else bool(timed_out)

        if normalized_mode in {"hit", "partial", "timeout"} and resolved_matched_len <= 0:
            resolved_matched_len = max(0, int(default_hit_len))
        if normalized_mode == "partial" and resolved_effective_len is None:
            resolved_effective_len = max(1, resolved_matched_len // 2)
        if normalized_mode == "timeout":
            resolved_ready = False
            resolved_timed_out = True
            resolved_effective_len = 0
        if normalized_mode == "pending":
            resolved_ready = False
            resolved_effective_len = 0
        if normalized_mode == "miss":
            resolved_matched_len = 0
            resolved_effective_len = 0

        return MockRemoteKVBehavior(
            matched_len=resolved_matched_len,
            ready=resolved_ready,
            effective_len=resolved_effective_len,
            timed_out=resolved_timed_out,
            tier=tier,
        )

    def _init_client(self) -> None:
        """延迟初始化外部 KVDPClient（需安装对应包）。"""
        try:
            from flexkv.common.config import ModelConfig as ExtModelConfig
            from flexkv.server.client import KVDPClient
            import torch

            if isinstance(self.model_config, dict):
                mc = self.model_config
                dtype = mc.get("dtype", torch.float16)
                if isinstance(dtype, str):
                    dtype = getattr(torch, str(dtype), torch.float16)
                cfg = ExtModelConfig(
                    num_layers=mc.get("num_layers", 32),
                    num_kv_heads=mc.get("num_kv_heads", 8),
                    head_size=mc.get("head_size", 128),
                    use_mla=mc.get("use_mla", False),
                    dtype=dtype,
                    tp_size=mc.get("tp_size", 1),
                    dp_size=mc.get("dp_size", 1),
                )
            else:
                cfg = self.model_config

            self._client = KVDPClient(
                server_recv_port=self.endpoint,
                model_config=cfg,
                dp_client_id=self.dp_client_id,
            )
            self._client.start_server_and_register()
            while not self._client.is_ready():
                time.sleep(0.1)
        except ImportError as e:
            logger.warning(
                "外部 KV 包未安装，回退到 stub 模式 (endpoint=%s): %s",
                self.endpoint,
                e,
            )
            self.stub_mode = True
            self._client = None
        except Exception as e:
            logger.warning(
                "外部 KV 初始化失败，回退到 stub 模式 (endpoint=%s): %s",
                self.endpoint,
                e,
            )
            self.stub_mode = True
            self._client = None

    def match(self, scope: str, token_ids: List[int]) -> MatchPlan:
        """匹配 prefix。Stub: matched_len=0。Real: 调用外部 get_match。"""
        if self._mock_service is not None:
            return self._mock_service.match(scope, token_ids)
        if self.stub_mode or self._client is None:
            return MatchPlan(matched_len=0, blocks=[], tier="gpu")

        try:
            import numpy as np
            arr = np.array(token_ids, dtype=np.int64)
            namespace = _scope_to_namespace(scope)
            result = self._client.get_match(
                arr,
                None,
                layer_granularity=-1,
                namespace=namespace,
            )
            if result is None:
                return MatchPlan(matched_len=0, blocks=[], tier="gpu")
            task_id, mask = result
            if isinstance(mask, dict):
                mask = list(mask.values())[0] if mask else None
            matched_len = int(mask.sum()) if mask is not None and hasattr(mask, "sum") else 0
            blocks = [
                BlockSpec(
                    block_id=f"{scope}:0:{matched_len}",
                    valid_len=matched_len,
                    start_token_idx=0,
                    end_token_idx=matched_len,
                )
            ] if matched_len > 0 else []
            plan = MatchPlan(matched_len=matched_len, blocks=blocks, tier="gpu")
            plan._remote_task_id = task_id  # type: ignore
            plan._remote_namespace = namespace  # type: ignore[attr-defined]
            return plan
        except Exception:
            return MatchPlan(matched_len=0, blocks=[], tier="gpu")

    def prefetch(self, plan: MatchPlan) -> AsyncHandle:
        """启动异步 prefetch。"""
        if self._mock_service is not None:
            handle = self._mock_service.prefetch(plan)
            handle._mock_plan = plan  # type: ignore[attr-defined]
            return handle
        self._handle_counter += 1
        hid = f"prefetch_{self._handle_counter}"

        if self.stub_mode:
            return AsyncHandle(id=hid, deadline_ts=0.0, status="done")

        task_id = getattr(plan, "_remote_task_id", None)
        if task_id is not None:
            self._pending_handles[hid] = task_id
        return AsyncHandle(id=hid, deadline_ts=0.0, status="pending")

    def wait(
        self,
        handle: AsyncHandle,
        policy: WaitPolicy,
        deadline_ts: float = 0.0,
    ) -> WaitResult:
        """等待 prefetch 完成。"""
        if self._mock_service is not None:
            result = self._mock_service.wait(handle, policy, deadline_ts)
            plan = getattr(handle, "_mock_plan", None)
            if plan is not None:
                plan._mock_effective_len = result.effective_len  # type: ignore[attr-defined]
                plan._mock_timed_out = result.timed_out  # type: ignore[attr-defined]
            return result
        if self.stub_mode:
            return WaitResult(ready=True, effective_len=0)

        task_id = self._pending_handles.get(handle.id)
        if task_id is None:
            return WaitResult(ready=True, effective_len=0)

        if self._client is None:
            return WaitResult(ready=False, effective_len=0, timed_out=True)

        try:
            timeout = max(0.1, (deadline_ts - time.time()) if deadline_ts > 0 else 20.0)
            completely = policy == WaitPolicy.WAIT_COMPLETE
            status = self._client.wait([task_id], wait_timeout=timeout, completely=completely)
            if status:
                from flexkv.common.request import KVResponseStatus
                if all(getattr(s, "status", s) == KVResponseStatus.SUCCESS for s in status.values()):
                    self._pending_handles.pop(handle.id, None)
                    return WaitResult(ready=True, effective_len=0)
            return WaitResult(ready=False, effective_len=0, timed_out=True)
        except Exception:
            return WaitResult(ready=False, effective_len=0, timed_out=True)

    def get(self, plan: MatchPlan, dst: object) -> None:
        """Copy blocks to dst。wait 后 KV 已在 slot，此处可选校验。"""
        pass

    def get_past_key_values(self, plan: MatchPlan) -> Optional[Any]:
        """返回 HF 格式的 past_key_values，供 decode-only 注入。

        扩展点：子类或通过 _get_past_key_values_impl 注入实现。
        当前默认返回 None（外部服务未暴露 KV 张量）。
        使用 HybridKVStoreAdapter 时可回退到 InMemoryKVCache。
        """
        if self._mock_service is not None:
            return self._mock_service.get_past_key_values(plan)
        impl = getattr(self, "_get_past_key_values_impl", None)
        if impl is not None and callable(impl):
            return impl(plan)
        return None


# 向后兼容
FlexKVAdapter = RemoteKVAdapter
