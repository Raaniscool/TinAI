"""Compute-only CPU microbenchmark for the initial 0.7M-parameter model.

This measures model forward/backward/optimizer throughput on synthetic token IDs.
It excludes data loading, tokenization, and language quality; use it only as a
hardware-oriented first measurement, not as a full training-time prediction.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

try:
    import torch
    from torch.nn import functional as F
except ImportError as exc:
    torch = None
    F = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

from experiments.small_lm.model import ModelConfig, TinyGPT, parameter_count


def _rss_megabytes() -> float | None:
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


def run_benchmark(
    steps: int = 10,
    warmup_steps: int = 2,
    batch_size: int = 2,
    sequence_length: int = 256,
    threads: int = 2,
    seed: int = 17,
) -> dict[str, Any]:
    if torch is None:
        raise ModuleNotFoundError(
            "PyTorch is required. Install the optional CPU dependencies."
        ) from _TORCH_IMPORT_ERROR
    if min(steps, batch_size, sequence_length, threads) <= 0:
        raise ValueError("steps, batch_size, sequence_length, and threads must be positive")
    if warmup_steps < 0:
        raise ValueError("warmup_steps cannot be negative")

    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    config = ModelConfig(
        vocab_size=2048,
        block_size=sequence_length,
        n_layer=2,
        n_head=4,
        n_embd=128,
        dropout=0.05,
    )
    model = TinyGPT(config).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    inputs = torch.randint(0, config.vocab_size, (batch_size, sequence_length))
    targets = torch.randint(0, config.vocab_size, (batch_size, sequence_length))

    def one_step() -> float:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(
            logits.reshape(-1, config.vocab_size), targets.reshape(-1)
        )
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Non-finite loss during CPU benchmark")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return float(loss.item())

    for _ in range(warmup_steps):
        one_step()

    started = time.perf_counter()
    final_loss = None
    for _ in range(steps):
        final_loss = one_step()
    elapsed = max(time.perf_counter() - started, 1e-9)
    tokens = steps * batch_size * sequence_length
    return {
        "format_version": 1,
        "benchmark_type": "synthetic_compute_only",
        "device": "cpu",
        "torch_version": torch.__version__,
        "seed": seed,
        "steps": steps,
        "warmup_steps": warmup_steps,
        "batch_size": batch_size,
        "sequence_length": sequence_length,
        "threads": threads,
        "model_config": config.to_dict(),
        "parameters": parameter_count(model),
        "elapsed_seconds": round(elapsed, 4),
        "average_step_milliseconds": round(elapsed * 1000 / steps, 3),
        "tokens_processed": tokens,
        "tokens_per_second": round(tokens / elapsed, 2),
        "final_synthetic_loss": round(final_loss or 0.0, 6),
        "process_rss_megabytes_after": _rss_megabytes(),
        "memory_note": "Post-run resident memory, not peak memory.",
        "limitations": [
            "Synthetic random token IDs; not a language-learning result.",
            "Excludes text loading, tokenizer work, and full-corpus evaluation.",
            "Hosted runner speed is not a substitute for measuring the user's own CPU.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output")
    args = parser.parse_args()
    report = run_benchmark(
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        threads=args.threads,
        seed=args.seed,
    )
    rendered = json.dumps(report, indent=2)
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
