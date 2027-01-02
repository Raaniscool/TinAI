"""Prepare leakage-safe English chat examples from OpenAssistant OASST1.

Input: the pinned OASST1 ready-messages JSONL.GZ file.
Output: train/validation/test JSONL split by conversation tree, plus a metadata manifest.
No network access or third-party Python packages are required by this module.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROLE_MAP = {"prompter": "user", "assistant": "assistant"}
MARKER_RE = re.compile(r"<\|")
WHITESPACE_RE = re.compile(r"\s+")


def _clean_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip()
    # Prevent message text from injecting the structural delimiters below.
    text = MARKER_RE.sub("< |", text).replace("|>", "| >")
    return WHITESPACE_RE.sub(" ", text)


def read_messages(path: str | Path) -> dict[str, dict[str, object]]:
    """Read flat OASST message records and index them by message_id."""
    source = Path(path)
    opener = gzip.open if source.suffix.lower() == ".gz" else open
    messages: dict[str, dict[str, object]] = {}
    with opener(source, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {source}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object at {source}:{line_number}")
            message_id = record.get("message_id")
            if not isinstance(message_id, str) or not message_id:
                raise ValueError(f"Missing message_id at {source}:{line_number}")
            if message_id in messages:
                raise ValueError(f"Duplicate message_id {message_id!r}")
            messages[message_id] = record
    if not messages:
        raise ValueError(f"No messages found in {source}")
    return messages


def _is_usable_assistant(record: dict[str, object]) -> bool:
    return (
        record.get("role") == "assistant"
        and record.get("lang") == "en"
        and record.get("deleted") is not True
        and record.get("synthetic") is not True
        and record.get("review_result") is True
        and bool(_clean_text(record.get("text")))
        and isinstance(record.get("message_tree_id"), str)
        and bool(record.get("message_tree_id"))
    )


def _conversation_path(
    assistant: dict[str, object],
    messages: dict[str, dict[str, object]],
    max_context_messages: int,
) -> list[dict[str, object]] | None:
    """Return a bounded root-to-assistant path with alternating English roles."""
    path: list[dict[str, object]] = []
    seen: set[str] = set()
    current: dict[str, object] | None = assistant
    while current is not None and len(path) < max_context_messages:
        message_id = current.get("message_id")
        if not isinstance(message_id, str) or message_id in seen:
            return None
        seen.add(message_id)
        if current.get("lang") != "en" or current.get("deleted") is True:
            return None
        role = current.get("role")
        if role not in ROLE_MAP or not _clean_text(current.get("text")):
            return None
        path.append(current)
        parent_id = current.get("parent_id")
        if not isinstance(parent_id, str) or not parent_id:
            current = None
        else:
            current = messages.get(parent_id)
            if current is None:
                return None

    path.reverse()
    tree_id = assistant.get("message_tree_id")
    if any(item.get("message_tree_id") != tree_id for item in path):
        return None
    # A training sample must begin with a user turn and end with an assistant turn.
    if not path or path[0].get("role") != "prompter" or path[-1].get("role") != "assistant":
        return None
    if len(path) % 2 != 0:
        return None
    expected = "prompter"
    for item in path:
        if item.get("role") != expected:
            return None
        expected = "assistant" if expected == "prompter" else "prompter"
    return path


def _split_for_tree(tree_id: str) -> str:
    value = int(hashlib.sha256(tree_id.encode("utf-8")).hexdigest()[:16], 16) % 10_000
    if value < 9_000:
        return "train"
    if value < 9_500:
        return "validation"
    return "test"


def _render(path: list[dict[str, object]]) -> str:
    chunks = []
    for item in path:
        role = ROLE_MAP[str(item["role"])]
        chunks.append(f"<|{role}|>\n{_clean_text(item.get('text'))}\n")
    chunks.append("<|end|>")
    return "".join(chunks)


def prepare_oasst(
    input_path: str | Path,
    output_dir: str | Path,
    max_context_messages: int = 8,
) -> dict[str, object]:
    if max_context_messages < 2 or max_context_messages % 2 != 0:
        raise ValueError("max_context_messages must be an even integer of at least 2")
    messages = read_messages(input_path)
    splits: dict[str, list[dict[str, object]]] = {
        "train": [], "validation": [], "test": []
    }
    seen_text: set[str] = set()
    counters: Counter[str] = Counter()
    for assistant in messages.values():
        counters["messages_seen"] += 1
        if not _is_usable_assistant(assistant):
            continue
        counters["eligible_assistant_messages"] += 1
        path = _conversation_path(assistant, messages, max_context_messages)
        if path is None:
            counters["invalid_or_incomplete_paths"] += 1
            continue
        tree_id = str(assistant["message_tree_id"])
        rendered = _render(path)
        normalized = WHITESPACE_RE.sub(" ", rendered).strip().casefold()
        if normalized in seen_text:
            counters["duplicate_examples_removed"] += 1
            continue
        seen_text.add(normalized)
        split = _split_for_tree(tree_id)
        splits[split].append({
            "document_id": str(assistant["message_id"]),
            "source": "oasst1",
            "tree_id": tree_id,
            "text": rendered,
            "messages": [
                {"role": ROLE_MAP[str(item["role"])], "text": _clean_text(item.get("text"))}
                for item in path
            ],
            "message_count": len(path),
        })
        counters[f"{split}_examples"] += 1

    if not splits["train"] or not splits["validation"] or not splits["test"]:
        raise ValueError(
            "The filtered dataset did not populate all three splits; "
            "inspect filtering and tree distribution before training."
        )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for split_name, records in splits.items():
        records.sort(key=lambda item: item["document_id"])
        target = destination / f"{split_name}.jsonl"
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    tree_membership: dict[str, set[str]] = {}
    for split_name, records in splits.items():
        for record in records:
            tree_membership.setdefault(str(record["tree_id"]), set()).add(split_name)
    leaked_trees = sorted(tree for tree, names in tree_membership.items() if len(names) > 1)
    if leaked_trees:
        raise AssertionError(f"Conversation trees crossed splits: {len(leaked_trees)}")

    manifest: dict[str, object] = {
        "format_version": 1,
        "dataset": "OpenAssistant/oasst1",
        "source_file": Path(input_path).name,
        "license": "Apache-2.0 (verify upstream license and attribution before redistribution)",
        "filtering": {
            "assistant_language": "en",
            "assistant_review_result": True,
            "exclude_deleted": True,
            "exclude_synthetic_assistant_messages": True,
            "max_context_messages": max_context_messages,
            "split_unit": "message_tree_id",
            "split_ratios_approximate": {"train": 0.90, "validation": 0.05, "test": 0.05},
        },
        "counts": dict(counters),
        "split_examples": {name: len(records) for name, records in splits.items()},
        "unique_conversation_trees": len(tree_membership),
        "cross_split_tree_leaks": len(leaked_trees),
        "notes": [
            "Each example ends at one reviewed assistant message and includes its available bounded English parent context.",
            "Sibling replies from the same conversation tree are assigned to the same split.",
            "This is supervised chat data, not a replacement for broad next-token pretraining.",
            "The held-out test split must not be used for tokenizer training, model training, or prompt tuning.",
        ],
    }
    (destination / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="OASST1 ready messages .jsonl or .jsonl.gz")
    parser.add_argument("--output", default="data/processed/oasst1")
    parser.add_argument("--max-context-messages", type=int, default=8)
    args = parser.parse_args()
    report = prepare_oasst(args.input, args.output, args.max_context_messages)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
