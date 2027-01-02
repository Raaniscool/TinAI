"""Audit prepared LM data splits without displaying raw training text.

The report includes counts, source isolation, exact duplicate checks, hashes, and
optional exact tokenizer-token counts. It does not edit any source or split file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_records(path: Path) -> Iterator[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path.name}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object at {path.name}:{line_number}")
            document_id = record.get("document_id")
            source = record.get("source")
            text = record.get("text")
            if not all(isinstance(value, str) and value for value in (
                document_id, source, text
            )):
                raise ValueError(
                    f"Missing document_id, source, or text at {path.name}:{line_number}"
                )
            yield {
                "document_id": document_id,
                "source": source,
                "text": text,
            }


def audit_dataset(
    dataset_dir: str | Path,
    tokenizer_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(dataset_dir)
    manifest_path = root / "dataset_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists() else {}
    )
    tokenizer = None
    if tokenizer_path is not None:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ModuleNotFoundError(
                "Install experiments/small_lm/requirements.txt to count BPE tokens."
            ) from exc
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

    split_names = ("train", "validation", "test")
    report: dict[str, Any] = {
        "format_version": 1,
        "dataset_dir_name": root.name,
        "manifest_split_strategy": manifest.get("split_strategy", "unknown"),
        "splits": {},
        "source_splits": {},
        "source_overlap": [],
        "duplicate_document_ids": 0,
        "duplicate_normalized_text_records": 0,
        "cross_split_duplicate_text_records": 0,
        "tokenizer": None,
        "issues": [],
    }
    document_id_to_split: dict[str, str] = {}
    text_hash_to_splits: dict[str, set[str]] = defaultdict(set)
    source_to_splits: dict[str, set[str]] = defaultdict(set)

    for split_name in split_names:
        path = root / f"{split_name}.jsonl"
        if not path.is_file():
            report["issues"].append(f"Missing split file: {path.name}")
            continue

        document_count = 0
        word_count = 0
        character_count = 0
        token_count = 0
        word_lengths: list[int] = []
        source_stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {"documents": 0, "words": 0, "characters": 0}
        )
        duplicate_ids_here = 0
        duplicate_text_here = 0
        for record in _iter_records(path):
            document_count += 1
            text = record["text"]
            source = record["source"]
            words = len(text.split())
            characters = len(text)
            normalized = " ".join(text.casefold().split())
            content_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            word_count += words
            character_count += characters
            word_lengths.append(words)
            source_stats[source]["documents"] += 1
            source_stats[source]["words"] += words
            source_stats[source]["characters"] += characters
            source_to_splits[source].add(split_name)
            text_hash_to_splits[content_hash].add(split_name)
            if record["document_id"] in document_id_to_split:
                duplicate_ids_here += 1
            else:
                document_id_to_split[record["document_id"]] = split_name
            if text_hash_to_splits[content_hash] and (
                content_hash in getattr(audit_dataset, "_seen_hashes", set())
            ):
                duplicate_text_here += 1
            getattr(audit_dataset, "_seen_hashes", set()).add(content_hash)
            if tokenizer is not None:
                token_count += len(tokenizer.encode(text).ids)

        word_lengths.sort()
        split_report: dict[str, Any] = {
            "file_sha256": _sha256_file(path),
            "documents": document_count,
            "approximate_words": word_count,
            "characters": character_count,
            "min_document_words": word_lengths[0] if word_lengths else 0,
            "median_document_words": (
                word_lengths[len(word_lengths) // 2] if word_lengths else 0
            ),
            "max_document_words": word_lengths[-1] if word_lengths else 0,
            "duplicate_document_ids_within_or_before_split": duplicate_ids_here,
            "source_stats": dict(sorted(source_stats.items())),
        }
        if tokenizer is not None:
            split_report["tokenizer_tokens"] = token_count
        report["splits"][split_name] = split_report

    report["source_splits"] = {
        source: sorted(names) for source, names in sorted(source_to_splits.items())
    }
    report["source_overlap"] = sorted(
        source for source, names in source_to_splits.items() if len(names) > 1
    )
    report["duplicate_document_ids"] = (
        sum(
            split.get("duplicate_document_ids_within_or_before_split", 0)
            for split in report["splits"].values()
        )
    )
    report["duplicate_normalized_text_records"] = sum(
        len(names) > 0 for names in []
    )
    # Re-read only IDs and content hashes to count duplicates accurately across all splits.
    seen_text: dict[str, str] = {}
    duplicate_text_records = 0
    cross_split_duplicates = 0
    for split_name in split_names:
        path = root / f"{split_name}.jsonl"
        if not path.is_file():
            continue
        for record in _iter_records(path):
            fingerprint = hashlib.sha256(
                " ".join(record["text"].casefold().split()).encode("utf-8")
            ).hexdigest()
            previous_split = seen_text.get(fingerprint)
            if previous_split is not None:
                duplicate_text_records += 1
                if previous_split != split_name:
                    cross_split_duplicates += 1
            else:
                seen_text[fingerprint] = split_name

    report["duplicate_normalized_text_records"] = duplicate_text_records
    report["cross_split_duplicate_text_records"] = cross_split_duplicates
    if report["duplicate_document_ids"]:
        report["issues"].append("Duplicate document IDs appear across split files.")
    if cross_split_duplicates:
        report["issues"].append("Exact normalized text appears in more than one split.")
    if (
        report["manifest_split_strategy"] == "source"
        and report["source_overlap"]
    ):
        report["issues"].append(
            "Source-level holdout was requested but source labels appear in multiple splits."
        )
    for split_name in split_names:
        if split_name not in report["splits"] or report["splits"][split_name]["documents"] == 0:
            report["issues"].append(f"The {split_name} split is missing or empty.")

    if tokenizer is not None:
        report["tokenizer"] = {
            "path_name": Path(tokenizer_path).name,
            "vocab_size": tokenizer.get_vocab_size(),
        }
    report["status"] = "passed" if not report["issues"] else "warnings"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", nargs="?", default="data/processed")
    parser.add_argument("--tokenizer", help="Optional tokenizer.json for exact token counts")
    parser.add_argument("--output", default="dataset_audit.json")
    args = parser.parse_args()
    report = audit_dataset(args.dataset_dir, args.tokenizer)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if report["issues"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
