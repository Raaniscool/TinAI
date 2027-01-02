"""Audit the official BabyLM 2026 Strict-Small source files before preparation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

DATASET_ID = "BabyLM-community/BabyLM-2026-Strict-Small"
DATASET_CARD_URL = "https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small"
OFFICIAL_CARD_TOKEN_COUNTS = {
    "bnc_spoken.train.txt": 762_073,
    "childes.train.txt": 2_841_101,
    "gutenberg.train.txt": 2_557_721,
    "open_subtitles.train.txt": 2_282_877,
    "simple_wiki.train.txt": 1_531_437,
    "switchboard.train.txt": 24_791,
}
OFFICIAL_CARD_TOTAL_TOKENS = sum(OFFICIAL_CARD_TOKEN_COUNTS.values())


def _load_tokenizer(path: str | Path | None):
    if path is None:
        return None
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ModuleNotFoundError(
            "Install experiments/small_lm/requirements.txt to count BPE tokens."
        ) from exc
    return Tokenizer.from_file(str(path))


def _audit_file(path: Path, tokenizer: Any | None) -> dict[str, Any]:
    digest = hashlib.sha256()
    byte_count = line_count = nonempty = blank = invalid_utf8 = 0
    word_count = char_count = bpe_count = 0
    min_words: int | None = None
    max_words = 0

    with path.open("rb") as handle:
        for raw_line in handle:
            digest.update(raw_line)
            byte_count += len(raw_line)
            line_count += 1
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError:
                invalid_utf8 += 1
                continue
            text = line.strip()
            if not text:
                blank += 1
                continue
            words = len(text.split())
            nonempty += 1
            word_count += words
            char_count += len(text)
            min_words = words if min_words is None else min(min_words, words)
            max_words = max(max_words, words)
            if tokenizer is not None:
                bpe_count += len(tokenizer.encode(text).ids)

    return {
        "sha256": digest.hexdigest(),
        "bytes": byte_count,
        "lines_including_blank": line_count,
        "nonempty_lines": nonempty,
        "blank_lines": blank,
        "invalid_utf8_lines": invalid_utf8,
        "approximate_whitespace_words": word_count,
        "characters_excluding_line_endings": char_count,
        "line_words_min": min_words or 0,
        "line_words_max": max_words,
        "line_words_mean": round(word_count / nonempty, 3) if nonempty else 0,
        "local_tokenizer_tokens_without_boundary_tokens": (
            bpe_count if tokenizer is not None else None
        ),
    }


def audit_babylm_sources(
    source_dir: str | Path,
    revision: str = "main",
    tokenizer_path: str | Path | None = None,
) -> dict[str, Any]:
    """Hash and count expected source files without printing or editing text."""
    root = Path(source_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {root}")
    tokenizer = _load_tokenizer(tokenizer_path)
    expected = set(OFFICIAL_CARD_TOKEN_COUNTS)
    actual = {p.name for p in root.glob("*.txt") if p.is_file()}
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)

    total_keys = (
        "bytes", "lines_including_blank", "nonempty_lines", "blank_lines",
        "invalid_utf8_lines", "approximate_whitespace_words",
        "characters_excluding_line_endings",
    )
    totals: dict[str, Any] = {key: 0 for key in total_keys}
    totals["local_tokenizer_tokens_without_boundary_tokens"] = 0 if tokenizer else None
    files: dict[str, Any] = {}
    issues: list[str] = []

    for filename in sorted(expected):
        path = root / filename
        if not path.is_file():
            continue
        stats = _audit_file(path, tokenizer)
        stats["dataset_card_reported_tokens"] = OFFICIAL_CARD_TOKEN_COUNTS[filename]
        files[filename] = stats
        for key in total_keys:
            totals[key] += stats[key]
        if tokenizer is not None:
            totals["local_tokenizer_tokens_without_boundary_tokens"] += (
                stats["local_tokenizer_tokens_without_boundary_tokens"]
            )
        if stats["nonempty_lines"] == 0:
            issues.append(f"{filename} contains no non-empty UTF-8 lines.")
        if stats["invalid_utf8_lines"]:
            issues.append(
                f"{filename} contains {stats['invalid_utf8_lines']} invalid UTF-8 lines."
            )

    if missing:
        issues.append(f"Missing expected source files: {', '.join(missing)}")
    if unexpected:
        issues.append(f"Unexpected .txt files found: {', '.join(unexpected)}")

    card_total_present = sum(
        stats["dataset_card_reported_tokens"] for stats in files.values()
    )
    totals["dataset_card_reported_tokens_for_present_files"] = card_total_present
    if not missing and card_total_present != OFFICIAL_CARD_TOTAL_TOKENS:
        issues.append("Embedded dataset-card source counts do not sum to 10,000,000.")

    report: dict[str, Any] = {
        "format_version": 1,
        "dataset_id": DATASET_ID,
        "dataset_revision_recorded_by_user": revision,
        "dataset_card_url": DATASET_CARD_URL,
        "dataset_card_reported_unit": "tokens",
        "dataset_card_reported_total": OFFICIAL_CARD_TOTAL_TOKENS,
        "official_guidelines_budget_note": (
            "The 2026 guidelines describe Strict-Small as a 10M-word budget, "
            "while this dataset card labels its listed 10M total as tokens. "
            "These values are not interchangeable."
        ),
        "source_dir_name": root.name,
        "expected_files": sorted(expected),
        "missing_files": missing,
        "unexpected_txt_files": unexpected,
        "files": files,
        "totals": totals,
        "tokenizer": (
            {
                "filename": Path(tokenizer_path).name,
                "vocab_size": tokenizer.get_vocab_size(),
                "note": (
                    "Counts use this TinAI tokenizer and exclude document boundary "
                    "tokens; they are not expected to equal dataset-card counts."
                ),
            }
            if tokenizer is not None else None
        ),
        "issues": issues,
        "status": "passed" if not issues else "warnings",
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", help="Directory containing the six downloaded .txt files")
    parser.add_argument("--revision", default="main",
                        help="Downloaded Hugging Face revision; use a commit SHA when available")
    parser.add_argument("--tokenizer", help="Optional tokenizer.json for local BPE token counts")
    parser.add_argument("--output", default="babylm-source-audit.json")
    args = parser.parse_args()

    report = audit_babylm_sources(args.source_dir, args.revision, args.tokenizer)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if report["issues"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
