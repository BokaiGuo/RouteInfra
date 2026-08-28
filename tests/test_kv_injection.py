# SPDX-License-Identifier: Apache-2.0
"""
测试 KV 注入路径（_generate_with_kv_injection）。

使用 MockKVStoreWithInjection 验证当 get_past_key_values 返回有效数据时，
decode-only 路径能正确运行。FlexKV 当前不暴露 KV 张量，此 mock 用于接口验证。
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from routeinfra.fusion_infer.kv_controller.base import (  # noqa: E402
    AsyncHandle,
    BlockSpec,
    MatchPlan,
    WaitPolicy,
    WaitResult,
)


class MockKVStoreWithInjection:
    """Mock KVStore：match/prefetch/wait 返回匹配，get_past_key_values 返回合成 KV。"""

    def __init__(self, num_layers: int = 2, num_kv_heads: int = 2, head_dim: int = 64):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self._matched_len = 0

    def match(self, scope: str, token_ids: list) -> MatchPlan:
        self._matched_len = min(32, len(token_ids))
        blocks = (
            [
                BlockSpec(
                    block_id=f"{scope}:0:{self._matched_len}",
                    valid_len=self._matched_len,
                    start_token_idx=0,
                    end_token_idx=self._matched_len,
                )
            ]
            if self._matched_len > 0
            else []
        )
        return MatchPlan(matched_len=self._matched_len, blocks=blocks, tier="gpu")

    def prefetch(self, plan: MatchPlan) -> AsyncHandle:
        return AsyncHandle(id="mock_1", deadline_ts=0.0, status="done")

    def wait(
        self,
        handle: AsyncHandle,
        policy: WaitPolicy,
        deadline_ts: float = 0.0,
    ) -> WaitResult:
        return WaitResult(ready=True, effective_len=self._matched_len)

    def get_past_key_values(self, plan: MatchPlan):
        """返回 HF 格式 past_key_values（合成张量）。"""
        import torch

        matched = plan.matched_len
        if matched <= 0:
            return None
        # HF past: tuple of (key_states, value_states) per layer
        # key/value: (batch, num_heads, seq_len, head_dim)
        device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
        pkv = []
        for _ in range(self.num_layers):
            k = torch.zeros(1, self.num_kv_heads, matched, self.head_dim, device=device)
            v = torch.zeros(1, self.num_kv_heads, matched, self.head_dim, device=device)
            pkv.append((k, v))
        return tuple(pkv)


def test_mock_kvstore_match_prefetch():
    """Mock 的 match/prefetch/wait 行为。"""
    mock = MockKVStoreWithInjection()
    plan = mock.match("scope::a", list(range(50)))
    assert plan.matched_len == 32
    h = mock.prefetch(plan)
    r = mock.wait(h, WaitPolicy.TIMEOUT, 1.0)
    assert r.ready
    assert r.effective_len == 32


def test_mock_get_past_key_values():
    """Mock 返回的 past_key_values 格式正确。"""
    mock = MockKVStoreWithInjection(num_layers=2, num_kv_heads=2, head_dim=64)
    plan = MatchPlan(matched_len=16, blocks=[], tier="gpu")
    pkv = mock.get_past_key_values(plan)
    assert pkv is not None
    assert len(pkv) == 2
    for k, v in pkv:
        assert k.shape == (1, 2, 16, 64)
        assert v.shape == (1, 2, 16, 64)


def test_kv_injection_with_gpt2():
    """使用 GPT-2 小模型验证 KV 注入路径可运行。需 CUDA + 网络。"""
    import torch
    if not torch.cuda.is_available():
        return  # 无 CUDA 时跳过
    from routeinfra.fusion_infer.engine import FusionEngine, FusionEngineConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "gpt2"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=__import__("torch").float16,
            attn_implementation="eager",
        ).cuda()
    except Exception as e:
        pytest.skip(f"无法加载 {model_id}: {e}")

    n_layer = getattr(model.config, "n_layer", model.config.num_hidden_layers)
    n_head = getattr(model.config, "n_head", model.config.num_attention_heads)
    head_dim = model.config.hidden_size // n_head

    cfg = FusionEngineConfig(device="cuda", use_amp=False, prefetch_min_tokens=2)
    mock = MockKVStoreWithInjection(
        num_layers=n_layer,
        num_kv_heads=n_head,
        head_dim=head_dim,
    )
    engine = FusionEngine(config=cfg, tokenizer=tokenizer, model=model, kvstore=mock)
    sampling = {"max_tokens": 4, "temperature": 0, "top_p": 1.0}
    prompt = "The quick brown fox jumps over the lazy dog. " * 5
    result = engine.generate(prompt, sampling, scope="test")
    assert result.text
    assert result.prompt_tokens >= 1
    assert result.completion_tokens >= 1
