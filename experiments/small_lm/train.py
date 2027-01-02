"""Train and benchmark the small causal LM on CPU."""
from __future__ import annotations

import argparse
from array import array
import hashlib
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


class DocumentBlockDataset(Dataset):
    """Pack records into context windows without crossing source-file boundaries."""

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
        self.pad_token_id = pad_token_id
        self.tokens = array("I")
        self.blocks: list[tuple[int, int]] = []
        self.documents = 0
        self.valid_target_tokens = 0
        self.padding_slots = 0

        def append_source_stream(stream: array) -> None:
            if len(stream) < 2:
                return
            base = len(self.tokens)
            self.tokens.extend(stream)
            target_count = len(stream) - 1
            block_count = (target_count + sequence_length - 1) // sequence_length
            self.valid_target_tokens += target_count
            self.padding_slots += block_count * sequence_length - target_count
            for offset in range(0, target_count, sequence_length):
                valid_length = min(sequence_length + 1, len(stream) - offset)
                if valid_length >= 2:
                    self.blocks.append((base + offset, valid_length))

        current_source: str | None = None
        source_stream = array("I")
        path = Path(jsonl_path)
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                text = record.get("text")
                source = record.get("source")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Invalid text at {path}:{line_number}")
                if not isinstance(source, str) or not source:
                    raise ValueError(f"Invalid source at {path}:{line_number}")

                if current_source is not None and source != current_source:
                    append_source_stream(source_stream)
                    source_stream = array("I")
                current_source = source

                source_stream.extend(
                    [bos_token_id, *tokenizer.encode(text).ids, eos_token_id]
                )
                self.documents += 1
                if max_documents is not None and self.documents >= max_documents:
                    break

        append_source_stream(source_stream)
        if not self.blocks:
            raise ValueError(f"No usable token blocks found in {path}")

    def __len__(self) -> int:
        return len(self.blocks)

    @property
    def padding_fraction(self) -> float:
        total = self.valid_target_tokens + self.padding_slots
        return self.padding_slots / total if total else 0.0

    def __getitem__(self, index: int):
        start, valid_length = self.blocks[index]
        values = list(self.tokens[start:start + valid_length])
        inputs = values[:-1]
        targets = values[1:]
        missing = self.sequence_length - len(inputs)
        if missing > 0:
            inputs.extend([self.pad_token_id] * missing)
            targets.extend([self.pad_token_id] * missing)
        return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)

def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _memory_megabytes() -> float | None:
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


def _evaluate(model, dataset, batch_size: int, pad_id: int, max_batches: int) -> float | None:
    """Return token-weighted NLL over a deterministic, evenly spaced subset."""
    if dataset is None or len(dataset) == 0:
        return None
    sample_count = min(len(dataset), batch_size * max_batches)
    if sample_count < len(dataset):
        indices = torch.linspace(
            0, len(dataset) - 1, steps=sample_count
        ).round().long().unique().tolist()
        sampled_dataset = Subset(dataset, indices)
    else:
        sampled_dataset = dataset
    loader = DataLoader(
        sampled_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    total_nll = 0.0
    total_tokens = 0
    model.eval()
    with torch.inference_mode():
        for inputs, targets in loader:
            logits = model(inputs)
            token_count = int(targets.ne(pad_id).sum().item())
            if token_count == 0:
                continue
            nll = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=pad_id,
                reduction="sum",
            )
            if torch.isfinite(nll):
                total_nll += float(nll.item())
                total_tokens += token_count
    model.train()
    return total_nll / total_tokens if total_tokens else None


def train_model(args: argparse.Namespace) -> dict[str, Any]:
    if torch is None:
        raise ModuleNotFoundError(
            "PyTorch is required. Install the optional CPU ML packages with "
            "'python -m pip install -r experiments/small_lm/requirements.txt'."
        ) from _TORCH_IMPORT_ERROR
    if Tokenizer is None:
        raise ModuleNotFoundError(
            "The tokenizers package is required. Install experiments/small_lm/requirements.txt."
        ) from _TOKENIZERS_IMPORT_ERROR
    if (
        args.max_steps <= 0 or args.batch_size <= 0 or args.threads <= 0
        or args.eval_interval <= 0 or args.eval_batches <= 0
    ):
        raise ValueError(
            "max_steps, batch_size, threads, eval_interval, and eval_batches must be positive"
        )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    init_checkpoint_path = getattr(args, "init_checkpoint", None)
    tokenizer_path = Path(args.tokenizer)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer_config_path = tokenizer_path.with_name("tokenizer_config.json")
    tokenizer_metadata = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
    tokenizer_sha256 = _sha256_file(tokenizer_path)
    dataset_hashes = {
        "train_sha256": _sha256_file(args.train),
        "validation_sha256": _sha256_file(args.validation),
    }
    special = tokenizer_metadata["special_tokens"]
    pad_id = int(special["[PAD]"])
    bos_id = int(special["[BOS]"])
    eos_id = int(special["[EOS]"])

    train_data = DocumentBlockDataset(
        args.train, tokenizer, args.sequence_length, bos_id, eos_id, pad_id,
        args.limit_train_documents,
    )
    validation_data = DocumentBlockDataset(
        args.validation, tokenizer, args.sequence_length, bos_id, eos_id, pad_id,
        args.limit_validation_documents,
    )
    initial_checkpoint = None
    if init_checkpoint_path:
        initial_checkpoint = torch.load(
            init_checkpoint_path, map_location="cpu", weights_only=True
        )
        config = ModelConfig(**initial_checkpoint["model_config"])
        if config.vocab_size != tokenizer.get_vocab_size():
            raise ValueError("Initial checkpoint and tokenizer vocabulary sizes do not match")
        if config.block_size != args.sequence_length:
            raise ValueError("sequence_length must match the initial checkpoint block_size")
        model = TinyGPT(config).to(device)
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
        model = TinyGPT(config).to(device)
    count = parameter_count(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    if initial_checkpoint and "optimizer_state_dict" in initial_checkpoint:
        optimizer.load_state_dict(initial_checkpoint["optimizer_state_dict"])
    prior_training_state = (
        initial_checkpoint.get("training_state", {})
        if initial_checkpoint else {}
    )
    prior_steps = int(prior_training_state.get("completed_steps", 0))
    prior_tokens = int(prior_training_state.get("tokens_seen_total", 0))
    previous_tokenizer_hash = initial_checkpoint.get("tokenizer_sha256") if initial_checkpoint else None
    if previous_tokenizer_hash and previous_tokenizer_hash != tokenizer_sha256:
        raise ValueError("Initial checkpoint was trained with a different tokenizer file")
    previous_dataset_hashes = initial_checkpoint.get("dataset_hashes", {}) if initial_checkpoint else {}
    for key, current_hash in dataset_hashes.items():
        previous_hash = previous_dataset_hashes.get(key)
        if previous_hash and previous_hash != current_hash:
            raise ValueError(f"Initial checkpoint dataset mismatch for {key}")
    run_seed = args.seed + prior_steps
    random.seed(run_seed)
    torch.manual_seed(run_seed)
    loader_generator = torch.Generator().manual_seed(run_seed)
    loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        generator=loader_generator,
    )
    iterator = iter(loader)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int | None]] = []
    tokens_seen = 0
    started = time.perf_counter()
    training_step_seconds = 0.0
    last_validation_subset_loss = None

    for step in range(1, args.max_steps + 1):
        step_started = time.perf_counter()
        try:
            inputs, targets = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            inputs, targets = next(iterator)
        inputs, targets = inputs.to(device), targets.to(device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=pad_id,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at step {step}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        training_step_seconds += time.perf_counter() - step_started
        valid_tokens = int(targets.ne(pad_id).sum().item())
        tokens_seen += valid_tokens

        should_evaluate = (
            step == 1 or step % args.eval_interval == 0 or step == args.max_steps
        )
        if should_evaluate:
            last_validation_subset_loss = _evaluate(
                model, validation_data, args.batch_size, pad_id, args.eval_batches
            )
            history.append({
                "step": step,
                "train_loss": float(loss.item()),
                "validation_subset_loss": last_validation_subset_loss,
                "tokens_seen": tokens_seen,
            })
            elapsed = max(time.perf_counter() - started, 1e-9)
            print(
                f"step {step:>5}/{args.max_steps} "
                f"train_loss={loss.item():.4f} "
                f"validation_subset_loss={last_validation_subset_loss if last_validation_subset_loss is not None else 'n/a'} "
                f"tokens_per_second={tokens_seen / elapsed:.1f}",
                flush=True,
            )

    elapsed = max(time.perf_counter() - started, 1e-9)
    metrics = {
        "format_version": 1,
        "device": "cpu",
        "seed": args.seed,
        "parameters": count,
        "model_config": config.to_dict(),
        "initialized_from_checkpoint": bool(init_checkpoint_path),
        "loader_seed": run_seed,
        "tokenizer_sha256": tokenizer_sha256,
        "dataset_hashes": dataset_hashes,
        "steps_completed_before_run": prior_steps,
        "steps_completed_total": prior_steps + args.max_steps,
        "tokens_seen_before_run": prior_tokens,
        "tokens_seen_total": prior_tokens + tokens_seen,
        "train_blocks": len(train_data),
        "validation_blocks": len(validation_data),
        "train_target_tokens": train_data.valid_target_tokens,
        "validation_target_tokens": validation_data.valid_target_tokens,
        "train_padding_slots": train_data.padding_slots,
        "validation_padding_slots": validation_data.padding_slots,
        "train_padding_fraction": round(train_data.padding_fraction, 6),
        "validation_padding_fraction": round(validation_data.padding_fraction, 6),
        "batch_size": args.batch_size,
        "max_steps": args.max_steps,
        "sequence_length": args.sequence_length,
        "threads": args.threads,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "tokens_seen": tokens_seen,
        "elapsed_seconds": round(elapsed, 3),
        "training_step_seconds_excluding_validation": round(training_step_seconds, 3),
        "training_tokens_per_second_excluding_validation": round(
            tokens_seen / max(training_step_seconds, 1e-9), 2
        ),
        "wall_tokens_per_second_including_validation": round(tokens_seen / elapsed, 2),
        "last_validation_subset_loss": last_validation_subset_loss,
        "approximate_validation_subset_perplexity": (
            round(math.exp(last_validation_subset_loss), 4)
            if last_validation_subset_loss is not None and last_validation_subset_loss < 20 else None
        ),
        "validation_batches_sampled_per_check": args.eval_batches,
        "process_rss_megabytes_after_training": _memory_megabytes(),
        "history": history,
        "notes": "Smoke/benchmark metrics only; no human-rated language quality is implied.",
    }
    checkpoint = {
        "format_version": 1,
        "model_config": config.to_dict(),
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_state": {
            "completed_steps": prior_steps + args.max_steps,
            "tokens_seen_total": prior_tokens + tokens_seen,
            "seed": args.seed,
        },
        "training_stage": "causal_pretraining",
        "tokenizer_sha256": tokenizer_sha256,
        "dataset_hashes": dataset_hashes,
        "tokenizer_path": tokenizer_path.name,
        "special_tokens": special,
    }
    torch.save(checkpoint, output_dir / "model.pt")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/processed/train.jsonl")
    parser.add_argument("--validation", default="data/processed/validation.jsonl")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--init-checkpoint", help="Optional pretrained checkpoint to continue from")
    parser.add_argument("--output-dir", default="runs/first")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--limit-train-documents", type=int)
    parser.add_argument("--limit-validation-documents", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(json.dumps(train_model(args), indent=2))


if __name__ == "__main__":
    main()
