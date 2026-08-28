# SPDX-License-Identifier: Apache-2.0
"""KV layout - block <-> token slots mapping."""

from dataclasses import dataclass
from typing import Any, Dict, List

BLOCK_SIZE = 16


@dataclass
class BlockMeta:
    block_id: str
    valid_len: int
    start_token_idx: int
    end_token_idx: int


def make_block_ids(scope: str, token_ids: List[int], matched_len: int) -> List[BlockMeta]:
    blocks: List[BlockMeta] = []
    n = min(matched_len, len(token_ids))
    for start in range(0, n, BLOCK_SIZE):
        end = min(start + BLOCK_SIZE, n)
        valid_len = end - start
        block_id = f"{scope}:{start}:{end}"
        blocks.append(BlockMeta(block_id=block_id, valid_len=valid_len, start_token_idx=start, end_token_idx=end))
    return blocks


def reserve_slots_for_prefix(engine_kvpool: Any, matched_len: int) -> List[int]:
    num_blocks = (matched_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    return list(range(num_blocks))


def map_blocks_to_slots(blocks: List[BlockMeta], slot_ids: List[int]) -> Dict[str, slice]:
    result: Dict[str, slice] = {}
    for i, blk in enumerate(blocks):
        if i < len(slot_ids):
            result[blk.block_id] = slice(slot_ids[i], slot_ids[i] + 1)
    return result
