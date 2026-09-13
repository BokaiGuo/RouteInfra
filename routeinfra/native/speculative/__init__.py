# SPDX-License-Identifier: Apache-2.0
"""
Speculative Decoding Module

Implements speculative decoding to accelerate LLM inference by using a small
draft model to generate candidate tokens, which a larger target model then
verifies in parallel.

Expected speedup: 1.5-2.5x for compatible workloads.
"""

from routeinfra.native.speculative.decoder import SpeculativeDecoder
from routeinfra.native.speculative.verifier import DraftVerifier

__all__ = [
    "SpeculativeDecoder",
    "DraftVerifier",
]
