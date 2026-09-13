#!/usr/bin/env python3
"""
Speculative Decoding Demo

Demonstrates how to use RouteInfra's speculative decoding for 1.5-2.5x speedup.

Usage:
    python examples/speculative_decoding_demo.py
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from routeinfra.native.speculative import SpeculativeDecoder, SpeculativeConfig


def main():
    print("=" * 80)
    print("RouteInfra Speculative Decoding Demo")
    print("=" * 80)
    print()

    # Check GPU availability
    if not torch.cuda.is_available():
        print("⚠️  Warning: CUDA not available. Running on CPU (slower).")
        device = "cpu"
    else:
        device = "cuda"
        print(f"✅ Using device: {device}")
        print()

    # Load draft model (small, fast)
    print("Loading draft model (Qwen2.5-0.5B)...")
    draft_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B-Instruct",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    print("✅ Draft model loaded")
    print()

    # Load target model (large, accurate)
    print("Loading target model (Qwen2.5-1.5B)...")
    target_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-1.5B-Instruct",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    print("✅ Target model loaded")
    print()

    # Configure speculative decoding
    config = SpeculativeConfig(
        num_speculative_tokens=4,  # Generate 4 draft tokens per step
        use_margin_aware=True,  # Use margin-aware verification
        temperature=0.7,
        top_p=0.9,
    )

    decoder = SpeculativeDecoder(draft_model, target_model, config)
    print("✅ Speculative decoder initialized")
    print()

    # Test prompts
    prompts = [
        "Explain quantum computing in simple terms:",
        "Write a Python function to calculate fibonacci numbers:",
        "What are the benefits of using microservices architecture?",
    ]

    for i, prompt in enumerate(prompts, 1):
        print(f"\n{'=' * 80}")
        print(f"Example {i}: {prompt}")
        print('=' * 80)

        # Tokenize input
        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        if device == "cuda":
            input_ids = input_ids.cuda()

        # Generate tokens with speculative decoding
        generated_tokens = []
        max_tokens = 50

        print("\nGenerating tokens...")
        for step in range(max_tokens // 4):  # Each step may produce multiple tokens
            result = decoder.generate_step(input_ids)

            # Add accepted tokens
            generated_tokens.extend(result.tokens)

            # Update input_ids for next step
            new_tokens = torch.tensor([result.tokens], device=input_ids.device)
            input_ids = torch.cat([input_ids, new_tokens], dim=1)

            # Stop if we've generated enough tokens
            if len(generated_tokens) >= max_tokens:
                break

        # Decode generated text
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

        print(f"\n📝 Generated text:")
        print(f"{response}")
        print()

        # Show statistics
        stats = decoder.get_statistics()
        print(f"📊 Statistics:")
        print(f"  • Acceptance rate: {stats['acceptance_rate']:.1%}")
        print(f"  • Average tokens per step: {stats['avg_tokens_per_step']:.2f}")
        print(f"  • Total accepted: {stats['total_accepted']}")
        print(f"  • Total proposed: {stats['total_proposed']}")
        print(f"  • Estimated speedup: {stats['speedup_estimate']:.2f}x")

    print()
    print("=" * 80)
    print("Demo completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()
