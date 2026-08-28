# SPDX-License-Identifier: Apache-2.0
"""FusionInfer 请求调度（参考 SGLang RadixAttention、vLLM）。"""

from routeinfra.fusion_infer.scheduling.scheduler import schedule_requests

__all__ = ["schedule_requests"]
