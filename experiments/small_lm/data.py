"""Document-safe data preparation for small language-model experiments.

This module intentionally uses only the Python standard library. It never downloads
or modifies source material. Each input document is assigned wholly to one split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Document:
    document_id: str
    source: str
    text: str
    source_index: int = 0


def discover_text_files(inputs: Sequence[str | Path]) -> list[Path]:
    """Resolve TXT files from explicit paths or recursively from directories."""
    found: dict[str, Path] = {}
    for raw in inputs:
        path = Path(raw).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")
        if path.is_dir():
            candidates = path.rglob("*.txt")
        elif path.is_file() and path.suffix.lower() == ".txt":
            candidates = [path]
        else:
            raise ValueError(f"Input must be a .txt file or directory: {path}")
        for candidate in candidates:
            if candidate.is_file():
                resolved = candidate.resolve()
                found[str(resolved).casefold()] = resolved
    return sorted(found.values(), key=lambda item: str(item).casefold())


def read_text(path: Path) -> str:
    payload = path.read_bytes()
    if payload.startswith((b"\xff\xfe", b"\xfe\xff")):
        return payload.decode("utf-16")
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        return payload.decode("cp1252")


def clean_document(text: str) -> str:
    """Normalize layout while preserving wording, punctuation, and sentence order."""
    text = unicodedata.normalize("NFC", text).replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    start = re.search(
        r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text, flags=re.IGNORECASE | re.DOTALL,
    )
    if start:
        text = text[start.end():]
    end = re.search(
        r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text, flags=re.IGNORECASE | re.DOTALL,
    )
    if end:
        text = text[:end.start()]
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_source_text(text: str, mode: str) -> list[str]:
    """Split a source into documents without joining separate source lines."""
    if mode == "file":
        chunks = [text]
    elif mode == "paragraph":
        chunks = re.split(r"\n\s*\n+", text)
    elif mode == "line":
        chunks = text.splitlines()
    else:
        raise ValueError(f"Unknown document mode: {mode}")
    cleaned = [clean_document(chunk) for chunk in chunks]
    return [chunk for chunk in cleaned if chunk]


def load_documents(
    inputs: Sequence[str | Path],
    mode: str = "paragraph",
    min_characters: int = 3,
) -> tuple[list[Document], dict[str, int]]:
    """Load documents, removing exact normalized duplicates across all sources."""
    if min_characters < 1:
        raise ValueError("min_characters must be at least 1")
    paths = discover_text_files(inputs)
    if not paths:
        raise ValueError("No .txt files were found in the supplied input paths")

    documents: list[Document] = []
    duplicates = 0
    too_short = 0
    seen: set[str] = set()
    for path in paths:
        source_text = read_text(path)
        chunks = split_source_text(source_text, mode)
        for index, text in enumerate(chunks):
            if len(text) < min_characters:
                too_short += 1
                continue
            normalized = " ".join(text.casefold().split())
            fingerprint = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            if fingerprint in seen:
                duplicates += 1
                continue
            seen.add(fingerprint)
            identity = hashlib.sha256(
                f"{path.name}\0{index}\0{fingerprint}".encode("utf-8")
            ).hexdigest()[:20]
            # Store only a filename, not a user's absolute local path.
            documents.append(Document(identity, path.name, text, index))

    if len(documents) < 3:
        raise ValueError(
            f"Only {len(documents)} unique documents remain. At least three are "
            "needed for train/validation/test splits. Try --document-mode line "
            "for line-oriented corpora or paragraph for books."
        )
    stats = {
        "source_files": len(paths),
        "documents": len(documents),
        "exact_duplicates_removed": duplicates,
        "short_documents_removed": too_short,
    }
    return documents, stats


def split_documents(
    documents: Sequence[Document],
    seed: int = 17,
    train_ratio: float = 0.90,
    validation_ratio: float = 0.05,
    test_ratio: float = 0.05,
    strategy: str = "document",
) -> dict[str, list[Document]]:
    """Split documents while retaining their original order within each source."""
    ratios = (train_ratio, validation_ratio, test_ratio)
    if any(value <= 0 for value in ratios) or abs(sum(ratios) - 1.0) > 1e-8:
        raise ValueError("Split ratios must all be positive and sum to exactly 1")
    if strategy not in ("document", "source", "sequential"):
        raise ValueError(
            "Split strategy must be 'document', 'source', or 'sequential'"
        )

    grouped: dict[str, list[Document]] = defaultdict(list)
    for document in documents:
        grouped[document.source].append(document)

    result = {"train": [], "validation": [], "test": []}

    def order_key(item: Document) -> tuple[str, int, str]:
        return (item.source.casefold(), item.source_index, item.document_id)

    def counts_for_group(count: int) -> tuple[int, int]:
        if count < 3:
            raise ValueError("A source group needs at least three documents to split")
        train_count = max(1, int(count * train_ratio))
        validation_count = max(1, int(count * validation_ratio))
        if train_count + validation_count >= count:
            train_count = count - 2
            validation_count = 1
        return train_count, validation_count

    if strategy == "source":
        source_names = sorted(grouped)
        if len(source_names) < 3:
            raise ValueError(
                "Source-level splitting requires at least three distinct source "
                "files. Use --split-strategy document when only one or two "
                "source files are available."
            )
        rng = random.Random(seed)
        rng.shuffle(source_names)
        source_count = len(source_names)
        train_count = max(1, int(source_count * train_ratio))
        validation_count = max(1, int(source_count * validation_ratio))
        if train_count + validation_count >= source_count:
            train_count = source_count - 2
            validation_count = 1

        selected_sources = {
            "train": source_names[:train_count],
            "validation": source_names[train_count:train_count + validation_count],
            "test": source_names[train_count + validation_count:],
        }
        for split_name, names in selected_sources.items():
            result[split_name] = [
                document for name in names for document in grouped[name]
            ]
            result[split_name].sort(key=order_key)
        return result

    if strategy == "sequential":
        # Hold out contiguous tails from every source. This prevents adjacent
        # rows from the same dialogue/book section being randomly spread over
        # train, validation, and test.
        for source in sorted(grouped):
            ordered = sorted(
                grouped[source],
                key=lambda item: (item.source_index, item.document_id),
            )
            if len(ordered) < 3:
                result["train"].extend(ordered)
                continue
            train_count, validation_count = counts_for_group(len(ordered))
            validation_end = train_count + validation_count
            result["train"].extend(ordered[:train_count])
            result["validation"].extend(ordered[train_count:validation_end])
            result["test"].extend(ordered[validation_end:])

        for split in result.values():
            split.sort(key=order_key)
        if not result["validation"] or not result["test"]:
            raise ValueError(
                "Sequential splitting needs at least one source with three or "
                "more documents so validation and test can both be non-empty."
            )
        ids = [item.document_id for split in result.values() for item in split]
        if len(ids) != len(set(ids)):
            raise AssertionError("A document was assigned to more than one split")
        return result

    small_groups: list[Document] = []
    for source in sorted(grouped):
        group = grouped[source]
        if len(group) < 3:
            small_groups.extend(group)
            continue
        rng = random.Random(f"{seed}:{source}")
        ordered = list(group)
        rng.shuffle(ordered)
        train_count, validation_count = counts_for_group(len(ordered))
        result["train"].extend(ordered[:train_count])
        result["validation"].extend(
            ordered[train_count:train_count + validation_count]
        )
        result["test"].extend(ordered[train_count + validation_count:])

    if small_groups:
        rng = random.Random(seed)
        rng.shuffle(small_groups)
        if not result["validation"] or not result["test"]:
            if len(small_groups) < 3:
                raise ValueError(
                    "At least three documents are required across the dataset "
                    "to create train, validation, and test splits."
                )
            train_count, validation_count = counts_for_group(len(small_groups))
            result["train"].extend(small_groups[:train_count])
            result["validation"].extend(
                small_groups[train_count:train_count + validation_count]
            )
            result["test"].extend(small_groups[train_count + validation_count:])
        else:
            result["train"].extend(small_groups)

    for split in result.values():
        split.sort(key=order_key)

    if not result["validation"] or not result["test"]:
        raise ValueError(
            "Could not form non-empty validation and test splits. Supply more "
            "documents per source, or split a line-oriented corpus with "
            "--document-mode line."
        )
    if not result["train"]:
        raise ValueError("Training split is empty")
    ids = [item.document_id for split in result.values() for item in split]
    if len(ids) != len(set(ids)):
        raise AssertionError("A document was assigned to more than one split")
    return result

def write_jsonl(path: Path, documents: Iterable[Document]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for document in documents:
            handle.write(json.dumps(asdict(document), ensure_ascii=False) + "\n")
            count += 1
    return count


def prepare_dataset(
    inputs: Sequence[str | Path],
    output_dir: str | Path,
    mode: str = "paragraph",
    seed: int = 17,
    min_characters: int = 3,
    split_strategy: str = "document",
) -> dict[str, object]:
    documents, load_stats = load_documents(inputs, mode, min_characters)
    splits = split_documents(documents, seed=seed, strategy=split_strategy)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    split_counts = {
        name: write_jsonl(destination / f"{name}.jsonl", items)
        for name, items in splits.items()
    }
    word_counts = {
        name: sum(len(item.text.split()) for item in items)
        for name, items in splits.items()
    }
    manifest: dict[str, object] = {
        "format_version": 1,
        "document_mode": mode,
        "split_strategy": split_strategy,
        "seed": seed,
        "ratios_requested": {"train": 0.90, "validation": 0.05, "test": 0.05},
        "load_stats": load_stats,
        "split_documents": split_counts,
        "split_words_approximate": word_counts,
        "source_counts": dict(Counter(item.source for item in documents)),
        "deduplication": "exact normalized-text SHA-256; near-duplicates are not removed",
        "record_order": "source_index ascending within each source is preserved in each split",
        "paths": {
            name: f"{name}.jsonl"
            for name in ("train", "validation", "test")
        },
    }
    (destination / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="TXT files or directories")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument(
        "--document-mode", choices=("line", "paragraph", "file"),
        default="paragraph",
        help="Use 'line' for BabyLM text files whose rows are individual examples.",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--min-characters", type=int, default=3)
    parser.add_argument(
        "--split-strategy",
        choices=("document", "source", "sequential"),
        default="document",
        help=(
            "Randomly split documents, hold out whole source files, or use "
            "contiguous per-source train/validation/test sections."
        ),
    )
    args = parser.parse_args()
    manifest = prepare_dataset(
        args.inputs, args.output, args.document_mode, args.seed,
        args.min_characters, args.split_strategy,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
