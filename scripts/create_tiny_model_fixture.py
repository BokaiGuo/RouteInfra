#!/usr/bin/env python3
"""Create a tiny local tokenizer + causal LM fixture for CI and smoke benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast


def build_fixture(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "[UNK]": 3,
        "Hello": 4,
        "world": 5,
        "benchmark": 6,
        "test": 7,
        "alpha": 8,
        "beta": 9,
        "gamma": 10,
    }
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
    )
    fast_tokenizer.save_pretrained(output_dir)

    config = GPT2Config(
        vocab_size=len(vocab),
        n_positions=64,
        n_ctx=64,
        n_embd=32,
        n_layer=2,
        n_head=4,
        bos_token_id=vocab["<bos>"],
        eos_token_id=vocab["<eos>"],
        pad_token_id=vocab["<pad>"],
    )
    model = GPT2LMHeadModel(config)
    model.save_pretrained(output_dir, safe_serialization=True)
    return output_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a tiny local model fixture")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    out = build_fixture(Path(args.output_dir))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
