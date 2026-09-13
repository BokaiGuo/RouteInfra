# SPDX-License-Identifier: Apache-2.0
"""
Speculative Decoder - Core implementation of speculative decoding.

Uses a small draft model to generate K candidate tokens, which the target model
verifies in parallel. Accepted tokens are kept, rejected tokens trigger fallback.

References:
- Margin-Aware Verification: https://arxiv.org/html/2601.15498v1
- Information Gain Verification: https://arxiv.org/abs/2509.24328
- Optimal Block-Level Verification: https://arxiv.org/html/2403.10444v1
"""

from __future__ import annotations

import torch
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from routeinfra.native.speculative.verifier import DraftVerifier


@dataclass
class SpeculativeConfig:
    """Configuration for speculative decoding."""

    num_speculative_tokens: int = 4
    """Number of tokens to generate speculatively (K)."""

    use_margin_aware: bool = True
    """Use margin-aware verification for better acceptance rates."""

    fallback_on_reject: bool = True
    """Fall back to target model when draft is rejected."""

    temperature: float = 1.0
    """Sampling temperature."""

    top_p: float = 1.0
    """Nucleus sampling threshold."""


@dataclass
class SpeculativeResult:
    """Result from a speculative decoding step."""

    tokens: List[int]
    """Accepted tokens from this step."""

    num_drafted: int
    """Number of tokens drafted by draft model."""

    num_accepted: int
    """Number of tokens accepted by target model."""

    acceptance_rate: float
    """Ratio of accepted / drafted tokens."""

    used_fallback: bool = False
    """Whether fallback was triggered."""


class SpeculativeDecoder:
    """
    Speculative decoder for accelerating LLM inference.

    Algorithm:
    1. Draft model generates K candidate tokens auto-regressively
    2. Target model verifies all K+1 positions in parallel
    3. Accept prefix where draft matches target distribution
    4. On rejection, use target's output and continue

    Expected speedup: 1.5-2.5x depending on draft quality.
    """

    def __init__(
        self,
        draft_model: Any,
        target_model: Any,
        config: Optional[SpeculativeConfig] = None,
    ):
        """
        Initialize speculative decoder.

        Args:
            draft_model: Small, fast model for drafting candidates
            target_model: Large, accurate model for verification
            config: Speculative decoding configuration
        """
        self.draft_model = draft_model
        self.target_model = target_model
        self.config = config or SpeculativeConfig()
        self.verifier = DraftVerifier(use_margin_aware=self.config.use_margin_aware)

        # Statistics
        self.total_drafted = 0
        self.total_accepted = 0
        self.num_steps = 0

    def generate_step(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[Any] = None,
    ) -> SpeculativeResult:
        """
        Execute one speculative decoding step.

        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            past_key_values: Cached KV from previous iterations

        Returns:
            SpeculativeResult with accepted tokens and statistics
        """
        batch_size = input_ids.shape[0]
        device = input_ids.device

        # Step 1: Draft K candidate tokens using draft model
        draft_tokens, draft_logits = self._draft_candidates(
            input_ids,
            self.config.num_speculative_tokens
        )

        # Step 2: Verify candidates with target model in parallel
        # Target model processes [input_ids, draft_token_1, ..., draft_token_K]
        extended_input = torch.cat([input_ids, draft_tokens], dim=1)

        with torch.inference_mode():
            target_output = self.target_model(
                input_ids=extended_input,
                past_key_values=past_key_values,
                use_cache=True,
            )

        target_logits = target_output.logits
        new_past_key_values = target_output.past_key_values

        # Step 3: Verify each drafted token
        # Compare target's prediction at position i with draft's token at i+1
        accepted_tokens = []
        num_accepted = 0
        used_fallback = False

        for i in range(self.config.num_speculative_tokens):
            # Position in target output (accounts for input prefix)
            target_pos = input_ids.shape[1] + i - 1

            if target_pos < 0:
                # First token, always verify
                target_pos = 0

            # Get target's distribution at this position
            target_dist = torch.softmax(
                target_logits[:, target_pos, :] / self.config.temperature,
                dim=-1
            )

            # Get draft's token at next position
            draft_token = draft_tokens[:, i]

            # Verify using verifier
            is_accepted = self.verifier.verify_token(
                target_dist,
                draft_token,
                draft_logits[:, i, :] if i < draft_logits.shape[1] else None,
            )

            if is_accepted:
                accepted_tokens.append(draft_token.item())
                num_accepted += 1
            else:
                # Rejection: sample from target distribution and stop
                if self.config.fallback_on_reject:
                    fallback_token = self._sample_from_distribution(target_dist)
                    accepted_tokens.append(fallback_token.item())
                    used_fallback = True
                break

        # If all tokens accepted, add one more from target
        if num_accepted == self.config.num_speculative_tokens:
            final_pos = input_ids.shape[1] + self.config.num_speculative_tokens - 1
            final_dist = torch.softmax(
                target_logits[:, final_pos, :] / self.config.temperature,
                dim=-1
            )
            final_token = self._sample_from_distribution(final_dist)
            accepted_tokens.append(final_token.item())

        # Update statistics
        self.total_drafted += self.config.num_speculative_tokens
        self.total_accepted += num_accepted
        self.num_steps += 1

        acceptance_rate = num_accepted / self.config.num_speculative_tokens

        return SpeculativeResult(
            tokens=accepted_tokens,
            num_drafted=self.config.num_speculative_tokens,
            num_accepted=num_accepted,
            acceptance_rate=acceptance_rate,
            used_fallback=used_fallback,
        )

    def _draft_candidates(
        self,
        input_ids: torch.Tensor,
        num_tokens: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate K candidate tokens using draft model.

        Returns:
            (draft_tokens, draft_logits): Tokens and their logits
        """
        draft_tokens = []
        draft_logits_list = []
        current_input = input_ids

        with torch.inference_mode():
            for _ in range(num_tokens):
                output = self.draft_model(
                    input_ids=current_input,
                    use_cache=False,
                )

                logits = output.logits[:, -1, :]
                draft_logits_list.append(logits)

                # Sample next token
                probs = torch.softmax(logits / self.config.temperature, dim=-1)
                next_token = self._sample_from_distribution(probs)

                draft_tokens.append(next_token)
                # next_token is already [batch_size, 1], no need to unsqueeze
                current_input = torch.cat([current_input, next_token], dim=1)

        # Stack tokens: [batch_size, num_tokens]
        draft_tokens_tensor = torch.cat(draft_tokens, dim=1)
        # Stack logits: [batch_size, num_tokens, vocab_size]
        draft_logits_tensor = torch.stack(draft_logits_list, dim=1)

        return draft_tokens_tensor, draft_logits_tensor

    def _sample_from_distribution(
        self,
        probs: torch.Tensor,
    ) -> torch.Tensor:
        """Sample a token from probability distribution."""
        if self.config.top_p < 1.0:
            # Nucleus sampling
            sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

            # Remove tokens with cumulative probability above threshold
            sorted_indices_to_remove = cumulative_probs > self.config.top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False

            indices_to_remove = sorted_indices_to_remove.scatter(
                -1, sorted_indices, sorted_indices_to_remove
            )
            probs = probs.masked_fill(indices_to_remove, 0.0)
            probs = probs / probs.sum(dim=-1, keepdim=True)

        return torch.multinomial(probs, num_samples=1)

    def get_statistics(self) -> dict:
        """Get speculative decoding statistics."""
        if self.num_steps == 0:
            return {
                "total_drafted": 0,
                "total_accepted": 0,
                "acceptance_rate": 0.0,
                "num_steps": 0,
                "speedup_estimate": 1.0,
            }

        acceptance_rate = self.total_accepted / self.total_drafted
        # Speedup estimate: (K * acceptance_rate + 1) / (K + 1)
        # This accounts for parallel verification cost
        K = self.config.num_speculative_tokens
        speedup = (K * acceptance_rate + 1) / (K + 1) * K

        return {
            "total_drafted": self.total_drafted,
            "total_accepted": self.total_accepted,
            "acceptance_rate": acceptance_rate,
            "num_steps": self.num_steps,
            "speedup_estimate": speedup,
        }

    def reset_statistics(self):
        """Reset accumulated statistics."""
        self.total_drafted = 0
        self.total_accepted = 0
        self.num_steps = 0
