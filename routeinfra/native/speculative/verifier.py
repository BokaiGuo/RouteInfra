# SPDX-License-Identifier: Apache-2.0
"""
Draft Verifier - Verification logic for speculative decoding.

Implements margin-aware verification to improve acceptance rates and
reduce overhead from rejected tokens.

References:
- Margin-Aware Verification: https://arxiv.org/html/2601.15498v1
- Information Gain Methods: https://arxiv.org/abs/2509.24328
"""

from __future__ import annotations

import torch
from typing import Optional


class DraftVerifier:
    """
    Verifier for speculative decoding draft tokens.

    Implements two verification strategies:
    1. Standard: Accept if draft token matches target's greedy choice
    2. Margin-aware: Accept based on probability margin, improving acceptance rate
    """

    def __init__(
        self,
        use_margin_aware: bool = True,
        margin_threshold: float = 0.1,
    ):
        """
        Initialize verifier.

        Args:
            use_margin_aware: Use margin-aware verification
            margin_threshold: Probability margin for acceptance (typical: 0.05-0.2)
        """
        self.use_margin_aware = use_margin_aware
        self.margin_threshold = margin_threshold

    def verify_token(
        self,
        target_dist: torch.Tensor,
        draft_token: torch.Tensor,
        draft_logits: Optional[torch.Tensor] = None,
    ) -> bool:
        """
        Verify if a draft token should be accepted.

        Args:
            target_dist: Target model's probability distribution [batch, vocab_size]
            draft_token: Draft model's chosen token [batch]
            draft_logits: Draft model's logits (optional, for margin-aware)

        Returns:
            True if token is accepted, False otherwise
        """
        if self.use_margin_aware and draft_logits is not None:
            return self._margin_aware_verify(target_dist, draft_token, draft_logits)
        else:
            return self._standard_verify(target_dist, draft_token)

    def _standard_verify(
        self,
        target_dist: torch.Tensor,
        draft_token: torch.Tensor,
    ) -> bool:
        """
        Standard verification: accept if draft token probability is high enough.

        Original speculative decoding accepts if:
        p_target(draft_token) >= random uniform [0,1] * p_draft(draft_token)

        Simplified: accept if draft token is reasonably probable under target.
        """
        batch_size = target_dist.shape[0]

        # Get target's probability for draft token
        draft_token_idx = draft_token.squeeze()

        # Handle single element case
        if draft_token_idx.dim() == 0:
            draft_token_idx = draft_token_idx.unsqueeze(0)

        if batch_size == 1:
            target_prob = target_dist[0, draft_token_idx[0]].item()
        else:
            target_prob = target_dist[range(batch_size), draft_token_idx].mean().item()

        # Accept if token has reasonable probability
        # Threshold: top-k tokens account for most probability mass
        threshold = 0.05  # Accept if token has >5% probability
        return target_prob >= threshold

    def _margin_aware_verify(
        self,
        target_dist: torch.Tensor,
        draft_token: torch.Tensor,
        draft_logits: torch.Tensor,
    ) -> bool:
        """
        Margin-aware verification: consider probability margin.

        Instead of just checking if draft token is probable, we check if
        the target's top choice is significantly better than the draft choice.

        This improves acceptance rates by being more lenient when the target
        doesn't have a strong preference.

        Algorithm:
        1. Find target's top token and its probability
        2. Get target's probability for draft token
        3. Accept if margin is small: p_top - p_draft < threshold
        """
        batch_size = target_dist.shape[0]

        # Get target's top token and probability
        target_top_prob, target_top_token = torch.max(target_dist, dim=-1)

        # Get target's probability for draft token
        draft_token_idx = draft_token.squeeze()

        # Handle single element case
        if draft_token_idx.dim() == 0:
            draft_token_idx = draft_token_idx.unsqueeze(0)

        if batch_size == 1:
            target_draft_prob = target_dist[0, draft_token_idx[0]]
        else:
            target_draft_prob = target_dist[range(batch_size), draft_token_idx].mean()

        # Calculate margin
        margin = (target_top_prob - target_draft_prob).mean().item()

        # Accept if:
        # 1. Draft token matches target's top choice, OR
        # 2. Margin is below threshold (target doesn't strongly prefer another token)
        draft_token_squeezed = draft_token.squeeze()
        target_top_squeezed = target_top_token.squeeze()

        # Handle scalar comparison
        if draft_token_squeezed.dim() == 0 and target_top_squeezed.dim() == 0:
            draft_is_top = draft_token_squeezed.item() == target_top_squeezed.item()
        else:
            draft_is_top = (draft_token_squeezed == target_top_squeezed).all().item()

        return draft_is_top or margin < self.margin_threshold

    def adjust_threshold(self, acceptance_rate: float):
        """
        Dynamically adjust margin threshold based on acceptance rate.

        If acceptance rate is too low (< 0.5), increase threshold (be more lenient).
        If acceptance rate is too high (> 0.8), decrease threshold (be more strict).

        This helps balance speedup vs. quality.
        """
        if not self.use_margin_aware:
            return

        target_acceptance = 0.65  # Target ~65% acceptance rate
        adjustment_rate = 0.05

        if acceptance_rate < target_acceptance - 0.1:
            # Too many rejections, be more lenient
            self.margin_threshold = min(0.3, self.margin_threshold + adjustment_rate)
        elif acceptance_rate > target_acceptance + 0.15:
            # Too many acceptances, might be accepting low-quality tokens
            self.margin_threshold = max(0.05, self.margin_threshold - adjustment_rate)
