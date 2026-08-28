"""Tests for layout adapter - block/token mapping."""

from routeinfra.fusion_infer.kv_controller.layout import (
    BLOCK_SIZE,
    make_block_ids,
    map_blocks_to_slots,
    reserve_slots_for_prefix,
)


def test_make_block_ids_matched_len_33():
    token_ids = list(range(100))
    blocks = make_block_ids("scope::qwen", token_ids, matched_len=33)
    assert len(blocks) == 3  # 33 / 16 = 3 blocks
    assert blocks[0].valid_len == 16
    assert blocks[0].start_token_idx == 0
    assert blocks[0].end_token_idx == 16
    assert blocks[1].valid_len == 16
    assert blocks[2].valid_len == 1


def test_reserve_slots_for_prefix():
    slots = reserve_slots_for_prefix(None, matched_len=33)
    num_blocks = (33 + BLOCK_SIZE - 1) // BLOCK_SIZE
    assert len(slots) == num_blocks


def test_map_blocks_to_slots():
    from routeinfra.fusion_infer.kv_controller.layout import BlockMeta

    blocks = [
        BlockMeta(block_id="b0", valid_len=16, start_token_idx=0, end_token_idx=16),
        BlockMeta(block_id="b1", valid_len=16, start_token_idx=16, end_token_idx=32),
    ]
    slot_ids = [0, 1]
    m = map_blocks_to_slots(blocks, slot_ids)
    assert "b0" in m
    assert "b1" in m
