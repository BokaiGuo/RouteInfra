# SPDX-License-Identifier: Apache-2.0
"""FusionInfer 运行时调优（参考 vLLM/SGLang CUDA 优化）。"""

from routeinfra.fusion_infer.runtime.tuning import apply_runtime_tuning

__all__ = ["apply_runtime_tuning"]
