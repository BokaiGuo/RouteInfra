# SPDX-License-Identifier: Apache-2.0
"""Optional supervised fine-tuning entry point for curated trajectories.

GRPO rewards are exposed by ``trajectory.verifier_gated_grpo_reward`` and must
be connected to a live CandidateEvaluator before online GRPO is launched.
Precomputed labels are intentionally not accepted as a substitute for online
candidate verification.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from .trajectory import TRAJECTORY_SCHEMA_VERSION


def load_split(path: str | Path, split: str) -> list[dict[str, object]]:
    """Load only schema-valid records assigned to the requested data split."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    records: list[dict[str, object]] = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            if record.get("schema_version") != TRAJECTORY_SCHEMA_VERSION:
                raise ValueError(f"unsupported trajectory schema on line {line_number}")
            if record.get("split") != split:
                continue
            if not record.get("eligible_positive") and not record.get("eligible_repair"):
                raise ValueError(f"ineligible training row on line {line_number}")
            messages = record.get("messages")
            if not isinstance(messages, list) or len(messages) != 3:
                raise ValueError(f"invalid messages on line {line_number}")
            records.append(record)
    return records


def train_sft(
    *,
    model: str,
    data: str | Path,
    output: str | Path,
    epochs: float = 2.0,
    learning_rate: float = 2e-5,
    batch_size: int = 1,
    gradient_accumulation: int = 16,
    max_length: int = 4096,
    seed: int = 20261203,
) -> Path:
    """Run optional TRL SFT over the train split and evaluate on validation."""
    if not model:
        raise ValueError("model path or model id is required")
    if not math.isfinite(epochs) or epochs <= 0:
        raise ValueError("epochs must be finite and > 0")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and > 0")
    if batch_size < 1 or gradient_accumulation < 1 or max_length < 128:
        raise ValueError("batch, accumulation, and sequence limits must be positive")
    train_records = load_split(data, "train")
    validation_records = load_split(data, "validation")
    if not train_records:
        raise ValueError("trajectory dataset has no training rows")
    if not validation_records:
        raise ValueError("trajectory dataset has no validation rows")

    try:
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "SFT requires the optional research-train dependencies "
            "(datasets, transformers, trl, peft)"
        ) from exc

    output_path = Path(output).resolve()
    if output_path.exists() and any(output_path.iterdir()):
        raise FileExistsError(f"training output directory is not empty: {output_path}")
    output_path.mkdir(parents=True, exist_ok=True)
    train_dataset = Dataset.from_list(
        [{"messages": row["messages"]} for row in train_records]
    )
    validation_dataset = Dataset.from_list(
        [{"messages": row["messages"]} for row in validation_records]
    )
    config = SFTConfig(
        output_dir=str(output_path),
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=gradient_accumulation,
        max_length=max_length,
        packing=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=seed,
        report_to=[],
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
    )
    trainer.train()
    trainer.save_model(str(output_path / "final"))
    trainer.save_state()
    (output_path / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "trajectory_schema": TRAJECTORY_SCHEMA_VERSION,
                "train_rows": len(train_records),
                "validation_rows": len(validation_records),
                "model": model,
                "seed": seed,
                "epochs": epochs,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "gradient_accumulation": gradient_accumulation,
                "max_length": max_length,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return output_path / "final"


def train_grpo(
    *,
    model: str,
    tasks: Sequence[Mapping[str, object]],
    reward_function: object,
    output: str | Path,
    config: Mapping[str, object],
) -> Path:
    """Run GRPO with live candidate evaluation as its reward function.

    Each dataset item must contain ``task_ids`` (stable task lookup keys) and
    ``prompt`` (chat messages without a reference completion). The supplied
    reward function must be an ``OnlineGRPOReward`` backed by a real
    ``LocalResearchHarness``/``CandidateEvaluator`` and an independent auditor.
    """
    if not model:
        raise ValueError("model path or model id is required")
    if not callable(reward_function):
        raise ValueError("reward_function must be callable")
    if not tasks:
        raise ValueError("GRPO requires at least one task")
    for index, task in enumerate(tasks):
        if not isinstance(task.get("task_ids"), str) or not task["task_ids"]:
            raise ValueError(f"task {index} requires a non-empty task_ids key")
        prompt = task.get("prompt")
        if not isinstance(prompt, list) or len(prompt) < 2:
            raise ValueError(f"task {index} requires a chat prompt with system and user messages")
        if any(not isinstance(message, Mapping) for message in prompt):
            raise ValueError(f"task {index} prompt messages must be objects")
    try:
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            "GRPO requires the optional research-train dependencies "
            "(datasets, transformers, trl, peft)"
        ) from exc

    output_path = Path(output).resolve()
    if output_path.exists() and any(output_path.iterdir()):
        raise FileExistsError(f"training output directory is not empty: {output_path}")
    output_path.mkdir(parents=True, exist_ok=True)
    options = dict(config)
    options.setdefault("output_dir", str(output_path))
    options.setdefault("report_to", [])
    grpo_config = GRPOConfig(**options)
    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=Dataset.from_list([dict(task) for task in tasks]),
        reward_funcs=[reward_function],
    )
    trainer.train()
    trainer.save_model(str(output_path / "final"))
    trainer.save_state()
    (output_path / "grpo_manifest.json").write_text(
        json.dumps(
            {
                "model": model,
                "task_count": len(tasks),
                "reward": "online-routeinfra-candidate-funnel-v1",
                "config": options,
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    return output_path / "final"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SFT a model on receipt-curated verified RouteInfra trajectories."
    )
    parser.add_argument("--model", required=True, help="local HF model path or model id")
    parser.add_argument("--data", required=True, type=Path, help="curated trajectory JSONL")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args(argv)
    result = train_sft(
        model=args.model,
        data=args.data,
        output=args.output,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        max_length=args.max_length,
        seed=args.seed,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
