# SPDX-License-Identifier: Apache-2.0
"""
Tests for speculative decoding module.
"""

import pytest
import torch
from unittest.mock import Mock, MagicMock

from routeinfra.native.speculative import SpeculativeDecoder, DraftVerifier
from routeinfra.native.speculative.decoder import SpeculativeConfig, SpeculativeResult


class TestDraftVerifier:
    """Tests for DraftVerifier."""

    def test_standard_verify_high_probability(self):
        """Test standard verification accepts high probability tokens."""
        verifier = DraftVerifier(use_margin_aware=False)

        # Target distribution strongly favors token 5
        target_dist = torch.zeros(1, 100)
        target_dist[0, 5] = 0.8
        target_dist[0, :] = torch.softmax(target_dist[0, :], dim=0)

        draft_token = torch.tensor([5])

        assert verifier.verify_token(target_dist, draft_token) is True

    def test_standard_verify_low_probability(self):
        """Test standard verification rejects low probability tokens."""
        verifier = DraftVerifier(use_margin_aware=False)

        # Target distribution strongly favors token 5
        target_dist = torch.zeros(1, 100)
        target_dist[0, 5] = 0.9
        target_dist[0, :] = torch.softmax(target_dist[0, :], dim=0)

        # Draft token has very low probability
        draft_token = torch.tensor([99])

        assert verifier.verify_token(target_dist, draft_token) is False

    def test_margin_aware_accepts_close_probabilities(self):
        """Test margin-aware verification accepts tokens with small margin."""
        verifier = DraftVerifier(use_margin_aware=True, margin_threshold=0.15)

        # Target slightly prefers token 5, but token 7 is close
        target_dist = torch.zeros(1, 100)
        target_dist[0, 5] = 0.35
        target_dist[0, 7] = 0.30
        target_dist[0, :] = torch.softmax(target_dist[0, :], dim=0)

        draft_token = torch.tensor([7])
        draft_logits = torch.zeros(1, 100)

        # Small margin should accept
        assert verifier.verify_token(target_dist, draft_token, draft_logits) is True

    def test_margin_aware_rejects_large_margin(self):
        """Test margin-aware verification rejects tokens with large margin."""
        verifier = DraftVerifier(use_margin_aware=True, margin_threshold=0.1)

        # Target strongly prefers token 5 over token 7
        target_dist = torch.zeros(1, 100)
        target_dist[0, 5] = 0.8
        target_dist[0, 7] = 0.05
        target_dist[0, :] = torch.softmax(target_dist[0, :], dim=0)

        draft_token = torch.tensor([7])
        draft_logits = torch.zeros(1, 100)

        # Large margin should reject
        assert verifier.verify_token(target_dist, draft_token, draft_logits) is False

    def test_adjust_threshold_increases_on_low_acceptance(self):
        """Test threshold increases when acceptance rate is low."""
        verifier = DraftVerifier(use_margin_aware=True, margin_threshold=0.1)

        initial_threshold = verifier.margin_threshold
        verifier.adjust_threshold(acceptance_rate=0.3)

        assert verifier.margin_threshold > initial_threshold

    def test_adjust_threshold_decreases_on_high_acceptance(self):
        """Test threshold decreases when acceptance rate is high."""
        verifier = DraftVerifier(use_margin_aware=True, margin_threshold=0.2)

        initial_threshold = verifier.margin_threshold
        verifier.adjust_threshold(acceptance_rate=0.9)

        assert verifier.margin_threshold < initial_threshold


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


class TestSpeculativeConfig:
    """Tests for SpeculativeConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = SpeculativeConfig()

        assert config.num_speculative_tokens == 4
        assert config.use_margin_aware is True
        assert config.fallback_on_reject is True
        assert config.temperature == 1.0
        assert config.top_p == 1.0

    def test_custom_config(self):
        """Test custom configuration values."""
        config = SpeculativeConfig(
            num_speculative_tokens=8,
            use_margin_aware=False,
            temperature=0.7,
        )

        assert config.num_speculative_tokens == 8
        assert config.use_margin_aware is False
        assert config.temperature == 0.7
