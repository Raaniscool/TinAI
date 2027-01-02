"""Evaluate assistant-only next-token loss on OASST's untouched test split."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
except ImportError as exc:  # pragma: no cover - checked by the CLI in dependency-light installs.
    torch = None
    nn = None
    DataLoader = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

try:
    from tokenizers import Tokenizer
except ImportError as exc:  # pragma: no cover
    Tokenizer = None
    _TOKENIZERS_IMPORT_ERROR = exc
else:
    _TOKENIZERS_IMPORT_ERROR = None

from experiments.small_lm.model import ModelConfig, TinyGPT
from experiments.small_lm.train_chat import AssistantOnlyDataset


def count_assistant_utf8_bytes(test_jsonl: str | Path) -> int:
    """Count assistant message bytes represented in the test examples."""
    total = 0
    path = Path(test_jsonl)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            messages = record.get("messages") if isinstance(record, dict) else None
            if not isinstance(messages, list):
                raise ValueError(f"Missing messages at {path}:{line_number}")
            for message in messages:
                if not isinstance(message, dict):
                    raise ValueError(f"Invalid message at {path}:{line_number}")
                if message.get("role") == "assistant":
                    value = message.get("text")
                    if not isinstance(value, str):
                        raise ValueError(f"Invalid assistant text at {path}:{line_number}")
                    total += len(value.encode("utf-8"))
    if total == 0:
        raise ValueError(f"No assistant text bytes found in {path}")
    return total


def evaluate_test_split(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    test_jsonl: str | Path,
    output_path: str | Path,
    batch_size: int = 8,
    threads: int = 2,
) -> dict[str, object]:
    if torch is None:
        raise ModuleNotFoundError("PyTorch is required.") from _TORCH_IMPORT_ERROR
    if Tokenizer is None:
        raise ModuleNotFoundError("Install experiments/small_lm/requirements.txt.") from _TOKENIZERS_IMPORT_ERROR
    if batch_size < 1 or threads < 1:
        raise ValueError("batch_size and threads must be positive")

    torch.set_num_threads(threads)
    tokenizer_file = Path(tokenizer_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    special = json.loads(
        tokenizer_file.with_name("tokenizer_config.json").read_text(encoding="utf-8")
    )["special_tokens"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = ModelConfig(**checkpoint["model_config"])
    if config.vocab_size != tokenizer.get_vocab_size():
        raise ValueError("Checkpoint and tokenizer vocabulary sizes do not match")
    model = TinyGPT(config)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    dataset = AssistantOnlyDataset(
        test_jsonl,
        tokenizer,
        sequence_length=config.block_size,
        bos_token_id=int(special["[BOS]"]),
        eos_token_id=int(special["[EOS]"]),
        pad_token_id=int(special["[PAD]"]),
    )
    assistant_utf8_bytes = count_assistant_utf8_bytes(test_jsonl)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0
    )
    total_nll = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for inputs, targets in loader:
            logits = model(inputs)
            count = int(targets.ne(-100).sum().item())
            if count == 0:
                continue
            nll = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            if not torch.isfinite(nll):
                raise FloatingPointError("Non-finite loss while evaluating held-out test split")
            total_nll += float(nll.item())
            total_tokens += count

    if total_tokens != dataset.supervised_tokens:
        raise AssertionError(
            f"Evaluated {total_tokens} targets, expected {dataset.supervised_tokens}"
        )
    mean_nll = total_nll / total_tokens
    report: dict[str, object] = {
        "format_version": 2,
        "split": "oasst1_test",
        "checkpoint": str(checkpoint_path),
        "tokenizer": str(tokenizer_path),
        "model_config": config.to_dict(),
        "documents": dataset.documents,
        "blocks": len(dataset),
        "assistant_targets_evaluated": total_tokens,
        "assistant_targets_expected": dataset.supervised_tokens,
        "assistant_utf8_bytes": assistant_utf8_bytes,
        "mean_negative_log_likelihood_nats_per_token": mean_nll,
        "perplexity_per_token": math.exp(mean_nll) if mean_nll < 20 else None,
        "assistant_bits_per_utf8_byte": total_nll / math.log(2) / assistant_utf8_bytes,
        "metric_notes": [
            "Per-token perplexity is not directly comparable between different vocabulary sizes.",
            "Bits per UTF-8 byte normalizes held-out assistant-text code length by the same underlying text bytes.",
            "The byte-normalized figure includes the model's EOS-token loss; it is a practical comparison metric, not a human quality score.",
        ],
        "warning": (
            "Held-out predictive metrics do not directly measure answer relevance, "
            "factuality, grammar, or conversational quality."
        ),
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--test", default="data/processed/oasst1/test.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(
        evaluate_test_split(
            args.checkpoint, args.tokenizer, args.test, args.output,
            args.batch_size, args.threads,
        ),
        indent=2,
    ))


if __name__ == "__main__":
    main()
