# SPDX-License-Identifier: Apache-2.0
"""
Tests for speculative decoder module.
"""

import pytest
import torch
from unittest.mock import Mock

from routeinfra.native.speculative.decoder import (
    SpeculativeDecoder,
    SpeculativeConfig,
    SpeculativeResult,
)


class TestSpeculativeDecoder:
    """Tests for SpeculativeDecoder."""

    def test_initialization(self):
        """Test decoder initializes correctly."""
        draft_model = Mock()
        target_model = Mock()

        decoder = SpeculativeDecoder(draft_model, target_model)

        assert decoder.draft_model == draft_model
        assert decoder.target_model == target_model
        assert decoder.config.num_speculative_tokens == 4
        assert decoder.total_drafted == 0
        assert decoder.total_accepted == 0

    def test_draft_candidates_generates_tokens(self):
        """Test draft model generates K candidate tokens."""
        draft_model = Mock()
        target_model = Mock()

        # Mock draft model output
        mock_output = Mock()
        mock_output.logits = torch.randn(1, 10, 100)
        draft_model.return_value = mock_output

        config = SpeculativeConfig(num_speculative_tokens=3)
        decoder = SpeculativeDecoder(draft_model, target_model, config)

        input_ids = torch.tensor([[1, 2, 3]])
        draft_tokens, draft_logits = decoder._draft_candidates(input_ids, 3)

        assert draft_tokens.shape == (1, 3)
        assert draft_logits.shape == (1, 3, 100)
        assert draft_model.call_count == 3

    def test_generate_step_returns_result(self):
        """Test generate_step returns SpeculativeResult."""
        draft_model = Mock()
        target_model = Mock()

        # Mock draft model output
        draft_output = Mock()
        draft_output.logits = torch.randn(1, 1, 100)
        draft_model.return_value = draft_output

        # Mock target model output
        target_output = Mock()
        target_output.logits = torch.randn(1, 8, 100)
        target_output.past_key_values = None
        target_model.return_value = target_output

        config = SpeculativeConfig(num_speculative_tokens=4)
        decoder = SpeculativeDecoder(draft_model, target_model, config)

        input_ids = torch.tensor([[1, 2, 3]])
        result = decoder.generate_step(input_ids)

        assert isinstance(result, SpeculativeResult)
        assert result.num_drafted == 4
        assert result.num_accepted >= 0
        assert 0.0 <= result.acceptance_rate <= 1.0
        assert len(result.tokens) > 0

    def test_statistics_tracking(self):
        """Test statistics are tracked correctly."""
        draft_model = Mock()
        target_model = Mock()

        draft_output = Mock()
        draft_output.logits = torch.randn(1, 1, 100)
        draft_model.return_value = draft_output

        target_output = Mock()
        target_output.logits = torch.randn(1, 8, 100)
        target_output.past_key_values = None
        target_model.return_value = target_output

        config = SpeculativeConfig(num_speculative_tokens=4)
        decoder = SpeculativeDecoder(draft_model, target_model, config)

        input_ids = torch.tensor([[1, 2, 3]])
        decoder.generate_step(input_ids)

        stats = decoder.get_statistics()

        assert stats["total_drafted"] == 4
        assert stats["num_steps"] == 1
        assert "acceptance_rate" in stats
        assert "speedup_estimate" in stats

    def test_reset_statistics(self):
        """Test statistics can be reset."""
        draft_model = Mock()
        target_model = Mock()

        draft_output = Mock()
        draft_output.logits = torch.randn(1, 1, 100)
        draft_model.return_value = draft_output

        target_output = Mock()
        target_output.logits = torch.randn(1, 8, 100)
        target_output.past_key_values = None
        target_model.return_value = target_output

        config = SpeculativeConfig(num_speculative_tokens=4)
        decoder = SpeculativeDecoder(draft_model, target_model, config)

        input_ids = torch.tensor([[1, 2, 3]])
        decoder.generate_step(input_ids)

        decoder.reset_statistics()

        assert decoder.total_drafted == 0
        assert decoder.total_accepted == 0
        assert decoder.num_steps == 0

    def test_nucleus_sampling(self):
        """Test nucleus sampling works correctly."""
        draft_model = Mock()
        target_model = Mock()

        config = SpeculativeConfig(top_p=0.9)
        decoder = SpeculativeDecoder(draft_model, target_model, config)

        # Create distribution with clear top-p structure
        probs = torch.tensor([[0.5, 0.3, 0.15, 0.04, 0.01]])

        sampled = decoder._sample_from_distribution(probs)

        assert sampled.shape == (1, 1)
        assert 0 <= sampled.item() < 5

    def test_multiple_steps_accumulate_stats(self):
        """Test multiple steps accumulate statistics correctly."""
        draft_model = Mock()
        target_model = Mock()

        draft_output = Mock()
        draft_output.logits = torch.randn(1, 1, 100)
        draft_model.return_value = draft_output

        target_output = Mock()
        target_output.logits = torch.randn(1, 8, 100)
        target_output.past_key_values = None
        target_model.return_value = target_output

        config = SpeculativeConfig(num_speculative_tokens=3)
        decoder = SpeculativeDecoder(draft_model, target_model, config)

        input_ids = torch.tensor([[1, 2, 3]])

        # Run 5 steps
        for _ in range(5):
            decoder.generate_step(input_ids)

        stats = decoder.get_statistics()

        assert stats["total_drafted"] == 15  # 3 * 5
        assert stats["num_steps"] == 5
