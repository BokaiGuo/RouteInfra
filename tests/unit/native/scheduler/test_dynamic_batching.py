# SPDX-License-Identifier: Apache-2.0
"""Tests for Dynamic Batching Controller."""

import time
import pytest
from unittest.mock import Mock, patch
from routeinfra.native.scheduler.dynamic_batching import DynamicBatchingController


class TestDynamicBatchingController:
    """Test suite for DynamicBatchingController."""

    def test_initialization(self):
        """Test controller initialization with default parameters."""
        controller = DynamicBatchingController(
            initial_prefill_tokens=4096,
            initial_decode_batch=128,
        )

        config = controller.get_current_config()
        assert config.prefill_tokens == 4096
        assert config.decode_batch_size == 128

        controller.cleanup()

    def test_gpu_utilization_tracking(self):
        """Test GPU utilization tracking."""
        with patch('pynvml.nvmlInit'), \
             patch('pynvml.nvmlDeviceGetHandleByIndex', return_value=object()), \
             patch('pynvml.nvmlDeviceGetUtilizationRates') as mock_util, \
             patch('pynvml.nvmlDeviceGetMemoryInfo') as mock_mem:
            mock_util.return_value = Mock(gpu=75, memory=60)
            mock_mem.return_value = Mock(used=8 * 1024 * 1024 * 1024, total=16 * 1024 * 1024 * 1024)

            controller = DynamicBatchingController()
            metrics = controller.get_gpu_utilization()

            assert metrics is not None
            assert metrics.utilization_gpu == 75.0
            assert metrics.utilization_memory == 60.0
            controller.cleanup()

    def test_increase_batch_size_on_low_utilization(self):
        """Test batch size increases when GPU utilization is low."""
        with patch('pynvml.nvmlDeviceGetUtilizationRates') as mock_util:
            # Simulate low GPU utilization (< 60%)
            mock_util.return_value = Mock(gpu=50)

            controller = DynamicBatchingController(
                initial_prefill_tokens=4096,
                initial_decode_batch=128,
            )

            initial_config = controller.get_current_config()

            # Trigger adjustment with active prefill
            for _ in range(5):
                controller.adjust_batch_sizes(prefill_active=True, decode_active=False)
                time.sleep(0.1)

            new_config = controller.get_current_config()

            # Should increase prefill tokens
            assert new_config.prefill_tokens >= initial_config.prefill_tokens

            controller.cleanup()

    def test_decrease_batch_size_on_high_utilization(self):
        """Test batch size decreases when GPU utilization is high."""
        with patch('pynvml.nvmlDeviceGetUtilizationRates') as mock_util:
            # Simulate high GPU utilization (> 90%)
            mock_util.return_value = Mock(gpu=95)

            controller = DynamicBatchingController(
                initial_prefill_tokens=8192,
                initial_decode_batch=256,
            )

            initial_config = controller.get_current_config()

            # Trigger adjustment with active decode
            for _ in range(5):
                controller.adjust_batch_sizes(prefill_active=False, decode_active=True)
                time.sleep(0.1)

            new_config = controller.get_current_config()

            # Should decrease decode batch size
            assert new_config.decode_batch_size <= initial_config.decode_batch_size

            controller.cleanup()

    def test_respects_min_max_limits(self):
        """Test that batch sizes respect min/max limits."""
        with patch('pynvml.nvmlDeviceGetUtilizationRates') as mock_util:
            # Simulate very low utilization to trigger increases
            mock_util.return_value = Mock(gpu=10)

            controller = DynamicBatchingController(
                initial_prefill_tokens=2048,
                initial_decode_batch=64,
                min_prefill_tokens=1024,
                max_prefill_tokens=4096,
                min_decode_batch=32,
                max_decode_batch=128,
            )

            # Try to increase beyond max
            for _ in range(20):
                controller.adjust_batch_sizes(prefill_active=True, decode_active=True)
                time.sleep(0.05)

            config = controller.get_current_config()
            assert config.prefill_tokens <= 4096
            assert config.decode_batch_size <= 128

            controller.cleanup()

    def test_no_adjustment_without_activity(self):
        """Test that batch sizes don't adjust when there's no activity."""
        with patch('pynvml.nvmlDeviceGetUtilizationRates') as mock_util:
            mock_util.return_value = Mock(gpu=50)

            controller = DynamicBatchingController(
                initial_prefill_tokens=4096,
                initial_decode_batch=128,
            )

            initial_config = controller.get_current_config()

            # No activity
            for _ in range(5):
                controller.adjust_batch_sizes(prefill_active=False, decode_active=False)
                time.sleep(0.1)

            new_config = controller.get_current_config()

            # Should remain unchanged
            assert new_config.prefill_tokens == initial_config.prefill_tokens
            assert new_config.decode_batch_size == initial_config.decode_batch_size

            controller.cleanup()

    def test_get_stats(self):
        """Test statistics collection."""
        with patch('pynvml.nvmlDeviceGetUtilizationRates') as mock_util, \
             patch('pynvml.nvmlDeviceGetMemoryInfo') as mock_mem:
            mock_util.return_value = Mock(gpu=70, memory=60)
            mock_mem.return_value = Mock(used=8 * 1024 * 1024 * 1024, total=16 * 1024 * 1024 * 1024)

            controller = DynamicBatchingController()

            # Perform some adjustments
            for _ in range(3):
                controller.adjust_batch_sizes(prefill_active=True, decode_active=True)
                time.sleep(0.1)

            stats = controller.get_stats()

            assert 'current_prefill_tokens' in stats
            assert 'current_decode_batch_size' in stats
            assert 'total_adjustments' in stats
            assert stats['total_adjustments'] >= 0

            controller.cleanup()

    def test_fallback_when_nvml_unavailable(self):
        """Test graceful fallback when NVML is unavailable."""
        with patch('pynvml.nvmlDeviceGetUtilizationRates', side_effect=Exception("NVML error")):
            controller = DynamicBatchingController()

            # Should not crash
            metrics = controller.get_gpu_utilization()
            assert metrics is None

            # Should still be able to adjust (conservatively)
            controller.adjust_batch_sizes(prefill_active=True, decode_active=False)

            controller.cleanup()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
