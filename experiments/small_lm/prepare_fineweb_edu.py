"""Stream and prepare a large, quality-filtered FineWeb-Edu corpus for TinAI.

The raw dataset is never committed. Records are streamed, exact normalized
duplicates are removed on disk, and stable document hashes assign whole
documents to train/validation/test without cross-split duplication.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Any


DATASET_ID = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG = "sample-10BT"
DATASET_CARD = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu"
DEFAULT_DATASET_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"


def _clean_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    text = unicodedata.normalize("NFC", value).replace("\x00", "")
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def _split_for_hash(fingerprint: str) -> str:
    bucket = int(fingerprint[:16], 16) % 10_000
    if bucket < 9_000:
        return "train"
    if bucket < 9_500:
        return "validation"
    return "test"


def prepare_records(
    records: Iterable[dict[str, Any]],
    output_dir: str | Path,
    *,
    target_words: int = 100_000_000,
    min_score: float = 3.0,
    min_characters: int = 200,
    revision: str = DEFAULT_DATASET_REVISION,
) -> dict[str, Any]:
    """Prepare a deterministic document-level split from streamed records."""
    if target_words < 1:
        raise ValueError("target_words must be positive")
    if min_characters < 1:
        raise ValueError("min_characters must be positive")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    database_path = destination / ".fineweb_dedup.sqlite3"
    counters: Counter[str] = Counter()
    split_words: Counter[str] = Counter()
    split_characters: Counter[str] = Counter()
    split_paths = {
        name: destination / f"{name}.jsonl"
        for name in ("train", "validation", "test")
    }

    try:
        with sqlite3.connect(database_path) as database:
            database.execute(
                "CREATE TABLE IF NOT EXISTS seen_text (fingerprint TEXT PRIMARY KEY)"
            )
            with (
                split_paths["train"].open("w", encoding="utf-8", newline="\n") as train_file,
                split_paths["validation"].open("w", encoding="utf-8", newline="\n") as validation_file,
                split_paths["test"].open("w", encoding="utf-8", newline="\n") as test_file,
            ):
                handles = {
                    "train": train_file,
                    "validation": validation_file,
                    "test": test_file,
                }
                for record in records:
                    counters["records_seen"] += 1
                    if not isinstance(record, dict):
                        counters["invalid_records"] += 1
                        continue

                    raw_score = record.get("score", record.get("int_score"))
                    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
                        counters["missing_or_invalid_scores"] += 1
                        continue
                    if float(raw_score) < min_score:
                        counters["below_quality_threshold"] += 1
                        continue

                    language = record.get("language")
                    if language not in (None, "", "en"):
                        counters["non_english_records"] += 1
                        continue

                    text = _clean_text(record.get("text"))
                    if len(text) < min_characters:
                        counters["too_short"] += 1
                        continue

                    normalized = " ".join(text.casefold().split())
                    fingerprint = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                    try:
                        database.execute(
                            "INSERT INTO seen_text(fingerprint) VALUES (?)",
                            (fingerprint,),
                        )
                    except sqlite3.IntegrityError:
                        counters["exact_duplicates_removed"] += 1
                        continue

                    words = len(text.split())
                    split_name = _split_for_hash(fingerprint)
                    source_index = counters["accepted_documents"]
                    row = {
                        "document_id": fingerprint[:24],
                        "source": "fineweb_edu_sample_10BT",
                        "source_index": source_index,
                        "text": text,
                    }
                    handles[split_name].write(
                        json.dumps(row, ensure_ascii=False) + "\n"
                    )
                    counters["accepted_documents"] += 1
                    counters[f"{split_name}_documents"] += 1
                    split_words[split_name] += words
                    split_characters[split_name] += len(text)
                    counters["accepted_words"] += words

                    if counters["accepted_documents"] % 10_000 == 0:
                        database.commit()
                    if counters["accepted_words"] >= target_words:
                        counters["target_reached"] = 1
                        break
            database.commit()
    finally:
        # The deduplication index is temporary. The manifest retains its result.
        if database_path.exists():
            database_path.unlink()

    if not all(counters.get(f"{name}_documents", 0) for name in ("train", "validation", "test")):
        raise ValueError(
            "The stream did not produce all three non-empty splits. "
            "Check the dataset config, score field, and stream availability."
        )

    manifest: dict[str, Any] = {
        "format_version": 1,
        "dataset": DATASET_ID,
        "configuration": DATASET_CONFIG,
        "revision_requested": revision,
        "dataset_card": DATASET_CARD,
        "quality_filter": {
            "score_field": "score (fallback: int_score)",
            "minimum_score_inclusive": min_score,
            "minimum_characters": min_characters,
            "language": "English when language metadata is present",
        },
        "target_words_approximate": target_words,
        "accepted_words_approximate": counters["accepted_words"],
        "accepted_characters": sum(split_characters.values()),
        "counts": dict(counters),
        "splits": {
            name: {
                "documents": counters[f"{name}_documents"],
                "approximate_words": split_words[name],
                "characters": split_characters[name],
                "file": split_paths[name].name,
            }
            for name in ("train", "validation", "test")
        },
        "split_strategy": "hash",
        "split_method": "stable SHA-256 of normalized full document; 90/5/5 buckets",
        "deduplication": "exact normalized-text SHA-256 using a temporary SQLite index",
        "notes": [
            "The target is an approximate whitespace-word count, not TinAI BPE tokens.",
            "Train the tokenizer on train.jsonl only, then use audit_data.py for exact token counts.",
            "The dataset revision should be pinned to a commit SHA for a reproducible final run.",
            "Review the dataset card and underlying source terms before redistribution; do not bundle raw web text in TinAI releases.",
        ],
    }
    (destination / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/processed/fineweb-edu-100m")
    parser.add_argument("--target-words", type=int, default=100_000_000)
    parser.add_argument("--min-score", type=float, default=3.0)
    parser.add_argument("--min-characters", type=int, default=200)
    parser.add_argument("--revision", default=DEFAULT_DATASET_REVISION)
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Install the data-preparation dependency with: "
            "python -m pip install 'datasets>=3.3,<5'"
        ) from exc

    stream = load_dataset(
        DATASET_ID,
        name=DATASET_CONFIG,
        split="train",
        streaming=True,
        revision=args.revision,
    )
    report = prepare_records(
        stream,
        args.output,
        target_words=args.target_words,
        min_score=args.min_score,
        min_characters=args.min_characters,
        revision=args.revision,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
