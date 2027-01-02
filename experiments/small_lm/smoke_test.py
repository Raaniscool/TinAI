"""Tiny end-to-end smoke test; generated text is not a quality benchmark."""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from experiments.small_lm.data import prepare_dataset
from experiments.small_lm.train_tokenizer import train_tokenizer
from experiments.small_lm.train import train_model
from experiments.small_lm.generate import generate_text, load_model


def run_smoke_test() -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="tinai-small-lm-") as folder:
        root = Path(folder)
        raw = root / "raw"
        raw.mkdir()
        source = raw / "sample.txt"
        subjects = [
            "A small bird", "The curious child", "A green plant", "The blue boat",
            "A quiet village", "The young teacher", "A bright star", "The old clock",
        ]
        predicates = [
            "watched the morning sunlight.", "learned a new idea today.",
            "moved slowly across the water.", "grew beside the garden wall.",
            "asked a thoughtful question.", "opened the wooden door.",
            "found a path through the forest.", "shared a simple story.",
        ]
        lines = [
            f"{subjects[index % len(subjects)]} {predicates[(index * 3) % len(predicates)]}"
            for index in range(240)
        ]
        source.write_text("\n".join(lines), encoding="utf-8")

        prepared = root / "processed"
        manifest = prepare_dataset([source], prepared, mode="line", seed=19)
        tokenizer_dir = root / "tokenizer"
        tokenizer_meta = train_tokenizer(
            prepared / "train.jsonl", tokenizer_dir, vocab_size=512, min_frequency=2
        )
        run_dir = root / "run"
        args = argparse.Namespace(
            train=str(prepared / "train.jsonl"),
            validation=str(prepared / "validation.jsonl"),
            tokenizer=str(tokenizer_dir / "tokenizer.json"),
            output_dir=str(run_dir),
            max_steps=5,
            batch_size=2,
            sequence_length=32,
            layers=1,
            heads=4,
            width=32,
            dropout=0.0,
            learning_rate=3e-4,
            weight_decay=0.1,
            threads=2,
            seed=19,
            eval_interval=2,
            eval_batches=3,
            limit_train_documents=100,
            limit_validation_documents=20,
        )
        metrics = train_model(args)
        model, tokenizer, special = load_model(
            str(run_dir / "model.pt"), str(tokenizer_dir / "tokenizer.json")
        )
        generated = generate_text(
            model, tokenizer, special, "A small bird",
            max_new_tokens=8, temperature=1.0, top_k=8,
        )
        if metrics["parameters"] <= 0 or not (run_dir / "model.pt").is_file():
            raise AssertionError("Training did not produce a valid checkpoint")
        return {
            "status": "passed",
            "documents": manifest["split_documents"],
            "tokenizer_vocab_size": tokenizer_meta["vocab_size"],
            "parameters": metrics["parameters"],
            "steps": metrics["max_steps"],
            "training_tokens_per_second_excluding_validation": (
                metrics["training_tokens_per_second_excluding_validation"]
            ),
            "wall_tokens_per_second_including_validation": (
                metrics["wall_tokens_per_second_including_validation"]
            ),
            "generated_continuation": generated,
            "note": "Smoke test validates plumbing only, not generation quality.",
        }


if __name__ == "__main__":
    import json
    print(json.dumps(run_smoke_test(), indent=2, ensure_ascii=True))
