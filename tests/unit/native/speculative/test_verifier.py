# SPDX-License-Identifier: Apache-2.0
"""
Tests for draft verifier module.
"""

import pytest
import torch

from routeinfra.native.speculative.verifier import DraftVerifier


class TestDraftVerifier:
    """Tests for DraftVerifier."""

    def test_initialization(self):
        """Test verifier initializes correctly."""
        verifier = DraftVerifier()

        assert verifier.use_margin_aware is True
        assert verifier.margin_threshold == 0.1

    def test_standard_verify_high_probability(self):
        """Test standard verification accepts high probability tokens."""
        verifier = DraftVerifier(use_margin_aware=False)

        # Target distribution strongly favors token 5
        logits = torch.full((1, 100), -10.0)  # Very low probability for all
        logits[0, 5] = 5.0  # High logit for token 5
        target_dist = torch.softmax(logits, dim=-1)

        draft_token = torch.tensor([5])

        assert verifier.verify_token(target_dist, draft_token) is True

    def test_standard_verify_low_probability(self):
        """Test standard verification rejects low probability tokens."""
        verifier = DraftVerifier(use_margin_aware=False)

        # Target distribution strongly favors token 5
        logits = torch.full((1, 100), -10.0)
        logits[0, 5] = 5.0  # High logit for token 5
        target_dist = torch.softmax(logits, dim=-1)

        # Draft token has very low probability
        draft_token = torch.tensor([99])

        assert verifier.verify_token(target_dist, draft_token) is False

    def test_standard_verify_medium_probability(self):
        """Test standard verification with medium probability tokens."""
        verifier = DraftVerifier(use_margin_aware=False)

        # Target distribution has moderate probability for token 7
        logits = torch.full((1, 100), -10.0)
        logits[0, 5] = 3.0   # High logit for token 5
        logits[0, 7] = 2.0   # Medium logit for token 7
        target_dist = torch.softmax(logits, dim=-1)

        draft_token = torch.tensor([7])

        # Should accept (probability > 0.05 threshold)
        assert verifier.verify_token(target_dist, draft_token) is True

    def test_margin_aware_accepts_top_token(self):
        """Test margin-aware verification accepts top token."""
        verifier = DraftVerifier(use_margin_aware=True, margin_threshold=0.1)

        # Target strongly prefers token 5
        logits = torch.full((1, 100), -10.0)
        logits[0, 5] = 5.0
        target_dist = torch.softmax(logits, dim=-1)

        draft_token = torch.tensor([5])
        draft_logits = torch.zeros(1, 100)

        # Top token should always be accepted
        assert verifier.verify_token(target_dist, draft_token, draft_logits) is True

    def test_margin_aware_accepts_close_probabilities(self):
        """Test margin-aware verification accepts tokens with small margin."""
        verifier = DraftVerifier(use_margin_aware=True, margin_threshold=0.15)

        # Target slightly prefers token 5, but token 7 is close
        logits = torch.full((1, 100), -10.0)
        logits[0, 5] = 1.5   # Slightly higher
        logits[0, 7] = 1.3   # Close second
        target_dist = torch.softmax(logits, dim=-1)

        draft_token = torch.tensor([7])
        draft_logits = torch.zeros(1, 100)

        # Small margin should accept
        assert verifier.verify_token(target_dist, draft_token, draft_logits) is True

    def test_margin_aware_rejects_large_margin(self):
        """Test margin-aware verification rejects tokens with large margin."""
        verifier = DraftVerifier(use_margin_aware=True, margin_threshold=0.1)

        # Target strongly prefers token 5 over token 7
        logits = torch.full((1, 100), -10.0)
        logits[0, 5] = 5.0    # Very high
        logits[0, 7] = 0.0    # Much lower
        target_dist = torch.softmax(logits, dim=-1)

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

    def test_adjust_threshold_stable_on_target_rate(self):
        """Test threshold stays stable near target acceptance rate."""
        verifier = DraftVerifier(use_margin_aware=True, margin_threshold=0.15)

        initial_threshold = verifier.margin_threshold
        verifier.adjust_threshold(acceptance_rate=0.65)

        # Should not change significantly
        assert abs(verifier.margin_threshold - initial_threshold) < 0.01

    def test_adjust_threshold_respects_bounds(self):
        """Test threshold adjustment respects min/max bounds."""
        verifier = DraftVerifier(use_margin_aware=True, margin_threshold=0.05)

        # Try to decrease below minimum
        verifier.adjust_threshold(acceptance_rate=0.95)
        assert verifier.margin_threshold >= 0.05

        verifier.margin_threshold = 0.28
        # Try to increase above maximum
        verifier.adjust_threshold(acceptance_rate=0.2)
        assert verifier.margin_threshold <= 0.3

    def test_batch_verification(self):
        """Test verification works with batch size > 1."""
        verifier = DraftVerifier(use_margin_aware=False)

        # Batch of 4 samples
        logits = torch.full((4, 100), -10.0)
        logits[:, 5] = 5.0  # High logit for token 5
        target_dist = torch.softmax(logits, dim=-1)

        draft_token = torch.tensor([5, 5, 5, 5])

        # All tokens should be accepted
        assert verifier.verify_token(target_dist, draft_token) is True

    def test_custom_threshold(self):
        """Test verifier with custom margin threshold."""
        verifier_strict = DraftVerifier(use_margin_aware=True, margin_threshold=0.05)
        verifier_lenient = DraftVerifier(use_margin_aware=True, margin_threshold=0.5)

        # Target prefers token 5, draft is token 7
        logits = torch.full((1, 100), -10.0)
        logits[0, 5] = 2.0    # Higher
        logits[0, 7] = 1.0    # Lower
        target_dist = torch.softmax(logits, dim=-1)

        draft_token = torch.tensor([7])
        draft_logits = torch.zeros(1, 100)

        # Strict should reject (margin ~0.46), lenient should accept
        assert verifier_strict.verify_token(target_dist, draft_token, draft_logits) is False
        assert verifier_lenient.verify_token(target_dist, draft_token, draft_logits) is True
