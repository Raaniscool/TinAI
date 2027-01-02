"""Train a byte-level BPE tokenizer using training documents only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

try:
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
except ImportError as exc:  # Delayed so the data-preparation command stays lightweight.
    Tokenizer = None
    _TOKENIZERS_IMPORT_ERROR = exc
else:
    _TOKENIZERS_IMPORT_ERROR = None

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]


def iter_training_text(path: str | Path) -> Iterator[str]:
    """Yield text from JSONL without reading the entire corpus into RAM."""
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {source}:{line_number}") from exc
            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Missing non-empty text at {source}:{line_number}")
            yield text


def count_training_documents(path: str | Path) -> int:
    with Path(path).open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def train_tokenizer(
    training_jsonl: str | Path,
    output_dir: str | Path,
    vocab_size: int = 2048,
    min_frequency: int = 2,
) -> dict[str, object]:
    if Tokenizer is None:
        raise ModuleNotFoundError(
            "The optional 'tokenizers' package is required. "
            "Install experiments/small_lm/requirements.txt."
        ) from _TOKENIZERS_IMPORT_ERROR
    if vocab_size < 300:
        raise ValueError("Byte-level BPE needs a vocabulary of at least 300")
    if min_frequency < 1:
        raise ValueError("min_frequency must be positive")

    training_jsonl = Path(training_jsonl)
    document_count = count_training_documents(training_jsonl)
    if document_count == 0:
        raise ValueError("The training split contains no documents")

    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = byte_level
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=byte_level.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(
        iter_training_text(training_jsonl),
        trainer=trainer,
        length=document_count,
    )

    special_ids = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
    if any(value is None for value in special_ids.values()):
        raise RuntimeError(f"Tokenizer did not create all special tokens: {special_ids}")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer_path = output / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    metadata = {
        "format_version": 1,
        "tokenizer_type": "byte_level_bpe",
        "vocab_size": tokenizer.get_vocab_size(),
        "requested_vocab_size": vocab_size,
        "min_frequency": min_frequency,
        "trained_documents": document_count,
        "training_data": str(training_jsonl.name),
        "special_tokens": special_ids,
    }
    (output / "tokenizer_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-jsonl", default="data/processed/train.jsonl")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(
        train_tokenizer(
            args.training_jsonl, args.output_dir, args.vocab_size, args.min_frequency
        ),
        indent=2,
    ))


if __name__ == "__main__":
    main()
