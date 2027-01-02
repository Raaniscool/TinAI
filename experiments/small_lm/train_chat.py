"""Supervised fine-tuning for TinAI using assistant-only loss on chat examples."""
from __future__ import annotations

import argparse
from array import array
import json
import math
import random
import time
from pathlib import Path
from typing import Any

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset, Subset
except ImportError as exc:
    torch = None
    nn = None
    DataLoader = None
    Dataset = object
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

try:
    from tokenizers import Tokenizer
except ImportError as exc:
    Tokenizer = None
    _TOKENIZERS_IMPORT_ERROR = exc
else:
    _TOKENIZERS_IMPORT_ERROR = None

from experiments.small_lm.model import ModelConfig, TinyGPT, parameter_count


class AssistantOnlyDataset(Dataset):
    """Pack chat turns into fixed blocks; only assistant content/end tokens incur loss."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer,
        sequence_length: int,
        bos_token_id: int,
        eos_token_id: int,
        pad_token_id: int,
        max_documents: int | None = None,
    ) -> None:
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least 2")
        if max_documents is not None and max_documents < 1:
            raise ValueError("max_documents must be at least 1")
        self.sequence_length = sequence_length
        self.input_tokens = array("I")
        self.target_tokens = array("i")
        self.blocks: list[int] = []
        self.documents = 0
        self.supervised_tokens = 0
        self.total_tokens = 0

        path = Path(jsonl_path)
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                messages = record.get("messages")
                if not isinstance(messages, list) or not messages:
                    raise ValueError(f"Missing structured messages at {path}:{line_number}")

                ids = [int(bos_token_id)]
                supervised = [False]
                expected_role = "user"
                for message in messages:
                    if not isinstance(message, dict):
                        raise ValueError(f"Invalid message at {path}:{line_number}")
                    role = message.get("role")
                    text = message.get("text")
                    if role != expected_role or not isinstance(text, str) or not text.strip():
                        raise ValueError(f"Invalid alternating chat messages at {path}:{line_number}")
                    marker = "<|user|>\n" if role == "user" else "<|assistant|>\n"
                    marker_ids = tokenizer.encode(marker).ids
                    content_ids = tokenizer.encode(text).ids
                    ids.extend(marker_ids)
                    supervised.extend([False] * len(marker_ids))
                    ids.extend(content_ids)
                    supervised.extend([role == "assistant"] * len(content_ids))
                    if role == "assistant":
                        ids.append(int(eos_token_id))
                        supervised.append(True)
                    else:
                        newline_ids = tokenizer.encode("\n").ids
                        ids.extend(newline_ids)
                        supervised.extend([False] * len(newline_ids))
                    expected_role = "assistant" if role == "user" else "user"

                self.documents += 1
                self.total_tokens += len(ids) - 1
                for start in range(0, len(ids) - 1, sequence_length):
                    end = min(start + sequence_length, len(ids) - 1)
                    input_block = ids[start:end]
                    target_block = [
                        ids[index + 1] if supervised[index + 1] else -100
                        for index in range(start, end)
                    ]
                    supervised_count = sum(value != -100 for value in target_block)
                    if supervised_count == 0:
                        continue
                    missing = sequence_length - len(input_block)
                    input_block.extend([int(pad_token_id)] * missing)
                    target_block.extend([-100] * missing)
                    offset = len(self.input_tokens)
                    self.input_tokens.extend(input_block)
                    self.target_tokens.extend(target_block)
                    self.blocks.append(offset)
                    self.supervised_tokens += supervised_count
                if max_documents is not None and self.documents >= max_documents:
                    break

        if not self.blocks:
            raise ValueError(f"No assistant-supervised token blocks found in {path}")

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, index: int):
        if torch is None:
            raise ModuleNotFoundError("PyTorch is required for chat training.")
        offset = self.blocks[index]
        end = offset + self.sequence_length
        return (
            torch.tensor(list(self.input_tokens[offset:end]), dtype=torch.long),
            torch.tensor(list(self.target_tokens[offset:end]), dtype=torch.long),
        )


def _evaluate(model, dataset, batch_size: int, max_batches: int) -> float | None:
    if dataset is None or len(dataset) == 0:
        return None
    sample_count = min(len(dataset), batch_size * max_batches)
    if sample_count < len(dataset):
        indices = torch.linspace(0, len(dataset) - 1, steps=sample_count).round().long().unique().tolist()
        dataset = Subset(dataset, indices)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    total_nll = 0.0
    total_tokens = 0
    model.eval()
    with torch.inference_mode():
        for inputs, targets in loader:
            logits = model(inputs)
            token_count = int(targets.ne(-100).sum().item())
            if token_count == 0:
                continue
            nll = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            if torch.isfinite(nll):
                total_nll += float(nll.item())
                total_tokens += token_count
    model.train()
    return total_nll / total_tokens if total_tokens else None


def train_chat(args: argparse.Namespace) -> dict[str, Any]:
    if torch is None:
        raise ModuleNotFoundError("PyTorch is required; install experiments/small_lm/requirements.txt.") from _TORCH_IMPORT_ERROR
    if Tokenizer is None:
        raise ModuleNotFoundError("Install experiments/small_lm/requirements.txt.") from _TOKENIZERS_IMPORT_ERROR
    if min(args.max_steps, args.batch_size, args.threads, args.eval_interval, args.eval_batches) <= 0:
        raise ValueError("Training steps, batch size, threads, and evaluation settings must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    tokenizer_path = Path(args.tokenizer)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    metadata_path = tokenizer_path.with_name("tokenizer_config.json")
    special = json.loads(metadata_path.read_text(encoding="utf-8"))["special_tokens"]
    pad_id = int(special["[PAD]"])
    bos_id = int(special["[BOS]"])
    eos_id = int(special["[EOS]"])

    train_data = AssistantOnlyDataset(
        args.train, tokenizer, args.sequence_length, bos_id, eos_id, pad_id,
        args.limit_train_documents,
    )
    validation_data = AssistantOnlyDataset(
        args.validation, tokenizer, args.sequence_length, bos_id, eos_id, pad_id,
        args.limit_validation_documents,
    )

    initial_checkpoint = None
    if args.init_checkpoint:
        initial_checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        config = ModelConfig(**initial_checkpoint["model_config"])
        if config.vocab_size != tokenizer.get_vocab_size():
            raise ValueError("Initial checkpoint and tokenizer vocabulary sizes do not match")
        if config.block_size != args.sequence_length:
            raise ValueError("sequence_length must match the initial checkpoint block_size")
        model = TinyGPT(config)
        model.load_state_dict(initial_checkpoint["state_dict"])
    else:
        config = ModelConfig(
            vocab_size=tokenizer.get_vocab_size(),
            block_size=args.sequence_length,
            n_layer=args.layers,
            n_head=args.heads,
            n_embd=args.width,
            dropout=args.dropout,
        )
        model = TinyGPT(config)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        drop_last=False, num_workers=0, generator=generator,
    )
    iterator = iter(loader)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int | None]] = []
    tokens_seen = 0
    started = time.perf_counter()
    training_seconds = 0.0

    for step in range(1, args.max_steps + 1):
        step_started = time.perf_counter()
        try:
            inputs, targets = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            inputs, targets = next(iterator)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite chat loss at step {step}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        training_seconds += time.perf_counter() - step_started
        tokens_seen += int(targets.ne(-100).sum().item())

        if step == 1 or step % args.eval_interval == 0 or step == args.max_steps:
            validation_loss = _evaluate(
                model, validation_data, args.batch_size, args.eval_batches
            )
            history.append({
                "step": step,
                "train_loss": float(loss.item()),
                "validation_loss": validation_loss,
                "assistant_tokens_seen": tokens_seen,
            })
            print(
                f"chat step {step}/{args.max_steps} "
                f"train_loss={loss.item():.4f} validation_loss={validation_loss}",
                flush=True,
            )

    elapsed = max(time.perf_counter() - started, 1e-9)
    metrics = {
        "format_version": 1,
        "stage": "supervised_chat_finetune",
        "device": "cpu",
        "seed": args.seed,
        "parameters": parameter_count(model),
        "model_config": config.to_dict(),
        "train_documents": train_data.documents,
        "validation_documents": validation_data.documents,
        "train_blocks": len(train_data),
        "validation_blocks": len(validation_data),
        "train_assistant_tokens": train_data.supervised_tokens,
        "validation_assistant_tokens": validation_data.supervised_tokens,
        "train_total_tokens": train_data.total_tokens,
        "validation_total_tokens": validation_data.total_tokens,
        "batch_size": args.batch_size,
        "max_steps": args.max_steps,
        "sequence_length": args.sequence_length,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "assistant_tokens_seen": tokens_seen,
        "elapsed_seconds": round(elapsed, 3),
        "training_tokens_per_second": round(tokens_seen / max(training_seconds, 1e-9), 2),
        "last_validation_loss": history[-1]["validation_loss"],
        "approximate_validation_perplexity": (
            round(math.exp(float(history[-1]["validation_loss"])), 4)
            if history[-1]["validation_loss"] is not None
            and float(history[-1]["validation_loss"]) < 20 else None
        ),
        "history": history,
        "initial_checkpoint": args.init_checkpoint,
        "notes": [
            "Loss is applied only to assistant message content and assistant end tokens.",
            "User messages are retained as context but masked from the training objective.",
            "Validation examples are split by conversation tree and are not used for gradient updates.",
            "A falling loss does not by itself prove useful or factual chat responses.",
        ],
    }
    checkpoint = {
        "format_version": 1,
        "model_config": config.to_dict(),
        "state_dict": model.state_dict(),
        "tokenizer_path": tokenizer_path.name,
        "special_tokens": special,
        "training_stage": "supervised_chat_finetune",
    }
    torch.save(checkpoint, output_dir / "model.pt")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/processed/oasst1/train.jsonl")
    parser.add_argument("--validation", default="data/processed/oasst1/validation.jsonl")
    parser.add_argument("--tokenizer", default="artifacts/babylm/tokenizer.json")
    parser.add_argument("--init-checkpoint")
    parser.add_argument("--output-dir", default="runs/chat")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--limit-train-documents", type=int)
    parser.add_argument("--limit-validation-documents", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(json.dumps(train_chat(args), indent=2))


if __name__ == "__main__":
    main()
