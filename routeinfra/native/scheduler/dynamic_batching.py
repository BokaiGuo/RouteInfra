# SPDX-License-Identifier: Apache-2.0
"""
Dynamic Batching - Iteration-level batch size adjustment.

Monitors GPU utilization and dynamically adjusts batch sizes within iterations
to maximize throughput. Target: 1.2-1.4x GPU utilization improvement.

Key features:
- Real-time GPU utilization monitoring
- Adaptive batch size scaling based on utilization
- Separate tuning for prefill_tokens and decode_batch_size
- Exponential moving average for stable adjustments
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

try:
    import pynvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False


@dataclass
class GPUUtilizationMetrics:
    """GPU utilization snapshot."""
    utilization_gpu: float  # GPU compute utilization (0-100)
    utilization_memory: float  # Memory utilization (0-100)
    memory_used_mb: float
    memory_total_mb: float
    timestamp: float


@dataclass
class BatchSizeConfig:
    """Dynamic batch size configuration."""
    prefill_tokens: int
    decode_batch_size: int
    last_adjustment_ts: float
    adjustment_count: int = 0


class DynamicBatchingController:
    """
    Controls batch sizes dynamically based on GPU utilization.

    Strategy:
    - Target 85-95% GPU utilization (sweet spot for throughput)
    - Increase batch size if utilization < 85%
    - Decrease batch size if utilization > 95% or OOM risk
    - Use exponential moving average to smooth fluctuations
    - Adjust every N iterations to allow system to stabilize
    """

    def __init__(
        self,
        initial_prefill_tokens: int = 8192,
        initial_decode_batch: int = 256,
        target_utilization: float = 0.90,  # Target 90% GPU util
        utilization_tolerance: float = 0.05,  # ±5% tolerance
        adjustment_interval: float = 2.0,  # Adjust every 2 seconds
        scale_factor: float = 1.2,  # Scale by 20% per adjustment
        min_prefill_tokens: int = 1024,
        max_prefill_tokens: int = 16384,
        min_decode_batch: int = 32,
        max_decode_batch: int = 512,
        ema_alpha: float = 0.3,  # Exponential moving average weight
    ):
        self.target_util = target_utilization
        self.tolerance = utilization_tolerance
        self.adjustment_interval = adjustment_interval
        self.scale_factor = scale_factor
        self.min_prefill = min_prefill_tokens
        self.max_prefill = max_prefill_tokens
        self.min_decode = min_decode_batch
        self.max_decode = max_decode_batch
        self.ema_alpha = ema_alpha

        self.config = BatchSizeConfig(
            prefill_tokens=initial_prefill_tokens,
            decode_batch_size=initial_decode_batch,
            last_adjustment_ts=time.perf_counter(),
        )

        # GPU monitoring
        self.device_id = 0
        self.gpu_handle = None
        self._init_nvml()

        # Running averages
        self.avg_gpu_util = 0.0
        self.avg_memory_util = 0.0
        self.sample_count = 0

    def _init_nvml(self) -> None:
        """Initialize NVML for GPU monitoring."""
        if not NVML_AVAILABLE:
            return
        try:
            pynvml.nvmlInit()
            self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
        except Exception:
            self.gpu_handle = None

    def get_gpu_utilization(self) -> Optional[GPUUtilizationMetrics]:
        """Get current GPU utilization metrics."""
        if not NVML_AVAILABLE or self.gpu_handle is None:
            return None

        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(self.gpu_handle)
            memory_info = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle)

            return GPUUtilizationMetrics(
                utilization_gpu=float(util.gpu),
                utilization_memory=float(util.memory),
                memory_used_mb=memory_info.used / (1024 * 1024),
                memory_total_mb=memory_info.total / (1024 * 1024),
                timestamp=time.perf_counter(),
            )
        except Exception:
            return None

    def update_utilization_avg(self, metrics: GPUUtilizationMetrics) -> None:
        """Update running average of GPU utilization using EMA."""
        if self.sample_count == 0:
            self.avg_gpu_util = metrics.utilization_gpu / 100.0
            self.avg_memory_util = metrics.utilization_memory / 100.0
        else:
            self.avg_gpu_util = (
                self.ema_alpha * (metrics.utilization_gpu / 100.0)
                + (1 - self.ema_alpha) * self.avg_gpu_util
            )
            self.avg_memory_util = (
                self.ema_alpha * (metrics.utilization_memory / 100.0)
                + (1 - self.ema_alpha) * self.avg_memory_util
            )
        self.sample_count += 1

    def should_adjust(self) -> bool:
        """Check if enough time has passed to adjust batch sizes."""
        now = time.perf_counter()
        elapsed = now - self.config.last_adjustment_ts
        return elapsed >= self.adjustment_interval and self.sample_count >= 3

    def adjust_batch_sizes(
        self,
        prefill_active: bool = True,
        decode_active: bool = True,
    ) -> bool:
        """
        Adjust batch sizes based on current GPU utilization.

        Returns:
            True if adjustment was made, False otherwise
        """
        # Always collect samples first
        metrics = self.get_gpu_utilization()
        if metrics is None:
            # No GPU monitoring available, keep current config
            return False

        self.update_utilization_avg(metrics)

        # Check if we should adjust based on time and sample count
        if not self.should_adjust():
            return False

        # Check if we're in the target range
        util_low = self.target_util - self.tolerance
        util_high = self.target_util + self.tolerance

        adjusted = False

        # Adjust prefill tokens
        if prefill_active:
            if self.avg_gpu_util < util_low:
                # Under-utilized: increase prefill tokens
                new_prefill = int(self.config.prefill_tokens * self.scale_factor)
                new_prefill = min(new_prefill, self.max_prefill)
                if new_prefill != self.config.prefill_tokens:
                    self.config.prefill_tokens = new_prefill
                    adjusted = True
            elif self.avg_gpu_util > util_high or self.avg_memory_util > 0.90:
                # Over-utilized or high memory pressure: decrease prefill tokens
                new_prefill = int(self.config.prefill_tokens / self.scale_factor)
                new_prefill = max(new_prefill, self.min_prefill)
                if new_prefill != self.config.prefill_tokens:
                    self.config.prefill_tokens = new_prefill
                    adjusted = True

        # Adjust decode batch size
        if decode_active:
            if self.avg_gpu_util < util_low:
                # Under-utilized: increase decode batch
                new_decode = int(self.config.decode_batch_size * self.scale_factor)
                new_decode = min(new_decode, self.max_decode)
                if new_decode != self.config.decode_batch_size:
                    self.config.decode_batch_size = new_decode
                    adjusted = True
            elif self.avg_gpu_util > util_high or self.avg_memory_util > 0.90:
                # Over-utilized or high memory pressure: decrease decode batch
                new_decode = int(self.config.decode_batch_size / self.scale_factor)
                new_decode = max(new_decode, self.min_decode)
                if new_decode != self.config.decode_batch_size:
                    self.config.decode_batch_size = new_decode
                    adjusted = True

        if adjusted:
            self.config.last_adjustment_ts = time.perf_counter()
            self.config.adjustment_count += 1

        return adjusted

    def get_current_config(self) -> BatchSizeConfig:
        """Get current batch size configuration."""
        return self.config

    def get_stats(self) -> dict:
        """Get statistics about batch size adjustments."""
        return {
            "current_prefill_tokens": self.config.prefill_tokens,
            "current_decode_batch_size": self.config.decode_batch_size,
            "avg_gpu_utilization": self.avg_gpu_util,
            "avg_memory_utilization": self.avg_memory_util,
            "total_adjustments": self.config.adjustment_count,
            "sample_count": self.sample_count,
        }

    def cleanup(self) -> None:
        """Cleanup NVML resources."""
        if NVML_AVAILABLE and self.gpu_handle is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
