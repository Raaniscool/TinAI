"""Run TinAI's fixed prompt set against a trained local model.

Evaluation prompts and outputs are deliberately kept outside the training corpus.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from tinai import generate_reply, load_model
from train import tokenize

ROOT = Path(__file__).resolve().parent
DEFAULT_PROMPTS_PATH = ROOT / "EVALUATION_PROMPTS.md"
DEFAULT_OUTPUT_PATH = ROOT / "evaluation-results.json"
EXPECTED_PROMPT_COUNT = 30
PUNCTUATION = {".", "!", "?", ",", ";", ":"}


def parse_evaluation_prompts(markdown: str) -> list[str]:
    """Extract only the numbered 30-prompt evaluation section."""
    prompts: list[str] = []
    in_prompt_section = False

    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped == "## 1. Casual conversation":
            in_prompt_section = True
            continue
        if in_prompt_section and stripped == "## Simple output scoring":
            break
        if not in_prompt_section:
            continue

        match = re.match(r"^([0-9]{1,2})\.\s+(.+?)\s*$", stripped)
        if match:
            prompts.append(match.group(2))

    return prompts


def evaluate_model(
    model: dict[str, Any],
    prompts: Sequence[str],
    max_words: int = 48,
) -> dict[str, Any]:
    """Record exact outputs and basic run metadata without auto-scoring relevance."""
    results: list[dict[str, Any]] = []
    for index, prompt in enumerate(prompts, start=1):
        started = time.perf_counter()
        reply = generate_reply(model, prompt=prompt, genre="all", max_words=max_words)
        elapsed_ms = (time.perf_counter() - started) * 1000
        reply_tokens = [
            token for token in tokenize(reply or "")
            if token not in PUNCTUATION
        ]
        results.append({
            "number": index,
            "prompt": prompt,
            "response": reply,
            "result": "retrieved_sentence" if reply else "no_match",
            "response_word_count": len(reply_tokens),
            "latency_ms": round(elapsed_ms, 3),
        })

    matched = sum(item["result"] == "retrieved_sentence" for item in results)
    summary = model.get("summary", {})
    return {
        "evaluation_name": "TinAI fixed 30-prompt sentence-retrieval baseline",
        "evaluation_prompt_count": len(prompts),
        "response_count": matched,
        "no_match_count": len(results) - matched,
        "response_rate": round(matched / len(results), 4) if results else 0.0,
        "automatic_relevance_score": None,
        "warning": (
            "Response rate is not a relevance or correctness score. "
            "Every retrieved sentence must be reviewed against its prompt."
        ),
        "model": {
            "model_type": model.get("model_type", "unknown"),
            "format_version": model.get("format_version"),
            "training_words": summary.get("training_words"),
            "retrieval_sentences": summary.get("retrieval_sentences"),
            "books": summary.get("books"),
            "genres": summary.get("genres"),
        },
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate TinAI on the fixed 30-prompt set."
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=DEFAULT_PROMPTS_PATH,
        help="Markdown file containing the fixed evaluation prompts.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="JSON report destination.",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=48,
        help="Maximum allowed words in a retrieved sentence.",
    )
    args = parser.parse_args(argv)

    if args.max_words <= 0:
        parser.error("--max-words must be positive")
    try:
        markdown = args.prompts.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"Could not read evaluation prompts: {exc}", file=sys.stderr)
        return 2

    prompts = parse_evaluation_prompts(markdown)
    if len(prompts) != EXPECTED_PROMPT_COUNT:
        print(
            f"Expected {EXPECTED_PROMPT_COUNT} fixed prompts, found {len(prompts)}.",
            file=sys.stderr,
        )
        return 2

    try:
        model = load_model()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Could not load trained TinAI model: {exc}", file=sys.stderr)
        return 2

    report = evaluate_model(model, prompts, max_words=args.max_words)
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        print(f"Could not write evaluation report: {exc}", file=sys.stderr)
        return 2

    print(
        f"Responses: {report['response_count']}/{report['evaluation_prompt_count']} "
        f"| No match: {report['no_match_count']}"
    )
    print("Reminder: response rate is not a relevance or correctness score.")
    for item in report["results"]:
        print(f"\n{item['number']:02d}. PROMPT: {item['prompt']}")
        print(f"    TinAI: {item['response'] or '[NO MATCH]'}")
        print(f"    Result: {item['result']} | {item['latency_ms']:.3f} ms")
    print(f"\nFull report saved to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
