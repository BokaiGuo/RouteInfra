# SPDX-License-Identifier: Apache-2.0
"""FusionInfer 批量预取（参考 SGLang Zero-Overhead Scheduling）。"""

from routeinfra.fusion_infer.prefetch.batch_prefetch import create_batch_prefetch_iterator
from routeinfra.fusion_infer.prefetch.tokenize_parallel import batch_tokenize_parallel, get_default_tokenize_workers

__all__ = [
    "create_batch_prefetch_iterator",
    "batch_tokenize_parallel",
    "get_default_tokenize_workers",
]
