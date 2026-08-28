# SPDX-License-Identifier: Apache-2.0
"""推理管道各阶段优化模块（参考 VLLM/SGLang/LightLLM）。"""

from routeinfra.core.inference.runtime_tuning import apply_inference_runtime_tuning
from routeinfra.core.inference.transfer import to_device
from routeinfra.core.inference.input_preparation import prepare_inputs_for_device
from routeinfra.core.inference.batch_prefetch import create_prefetch_iterator

__all__ = [
    "apply_inference_runtime_tuning",
    "to_device",
    "prepare_inputs_for_device",
    "create_prefetch_iterator",
]
