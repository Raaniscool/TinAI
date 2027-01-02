"""Evaluate multi-turn chat continuity with deterministic per-turn generation."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from experiments.small_lm.generate import generate_text, load_model


def read_dialogues(path: str | Path) -> list[dict[str, object]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format_version") != 1 or not isinstance(data.get("dialogues"), list):
        raise ValueError("Unsupported or malformed multi-turn evaluation file")
    dialogues = data["dialogues"]
    seen: set[str] = set()
    for dialogue in dialogues:
        if not isinstance(dialogue, dict):
            raise ValueError("Each dialogue must be an object")
        dialogue_id = dialogue.get("id")
        turns = dialogue.get("turns")
        if not isinstance(dialogue_id, str) or not dialogue_id.strip() or dialogue_id in seen:
            raise ValueError("Dialogue IDs must be non-empty and unique")
        seen.add(dialogue_id)
        if not isinstance(turns, list) or len(turns) < 2:
            raise ValueError(f"Dialogue {dialogue_id} must contain at least two turns")
        for turn in turns:
            if not isinstance(turn, dict) or not isinstance(turn.get("user"), str) or not turn["user"].strip():
                raise ValueError(f"Dialogue {dialogue_id} contains an invalid user turn")
            checks = turn.get("checks")
            if not isinstance(checks, list) or not checks or not all(isinstance(x, str) and x.strip() for x in checks):
                raise ValueError(f"Dialogue {dialogue_id} turns require evaluation checks")
    if not dialogues:
        raise ValueError("The multi-turn evaluation set is empty")
    return dialogues


def render_history(history: list[tuple[str, str]], user_text: str) -> str:
    pieces: list[str] = []
    for role, content in history:
        marker = "<|user|>" if role == "user" else "<|assistant|>"
        pieces.append(f"{marker}\n{content}\n")
    pieces.append(f"<|user|>\n{user_text}\n<|assistant|>\n")
    return "".join(pieces)


def clean_response(response: str) -> str:
    for marker in ("\n<|user|>", "\n<|assistant|>"):
        if marker in response:
            response = response.split(marker, 1)[0]
    return response.strip()




def context_window_diagnostics(prompt: str, tokenizer, block_size: int) -> dict[str, int | bool]:
    """Report how much of the rendered history the model can actually see."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    prompt_tokens = 1 + len(tokenizer.encode(prompt).ids)  # Include the BOS token.
    dropped = max(0, prompt_tokens - block_size)
    return {
        "prompt_tokens": prompt_tokens,
        "window_tokens": block_size,
        "prompt_tokens_dropped_from_left": dropped,
        "truncated": dropped > 0,
    }

def evaluate_dialogues(
    dialogues_path: str | Path,
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    output_path: str | Path,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 17,
    min_new_tokens: int = 12,
) -> dict[str, object]:
    import torch

    model, tokenizer, special = load_model(checkpoint_path, tokenizer_path)
    dialogues = read_dialogues(dialogues_path)
    results = []
    started_all = time.perf_counter()
    for dialogue_index, dialogue in enumerate(dialogues, start=1):
        history: list[tuple[str, str]] = []
        turns_out = []
        for turn_index, turn in enumerate(dialogue["turns"], start=1):
            prompt = render_history(history, turn["user"])
            turn_seed = (seed + dialogue_index * 1_000_003 + turn_index * 97_409) % (2**63 - 1)
            torch.manual_seed(turn_seed)
            context_info = context_window_diagnostics(prompt, tokenizer, model.config.block_size)
            started = time.perf_counter()
            response = generate_text(
                model, tokenizer, special, prompt,
                max_new_tokens, temperature, top_k, min_new_tokens,
            )
            response = clean_response(response)
            turns_out.append({
                "turn": turn_index,
                "user": turn["user"],
                "assistant": response,
                "checks": turn["checks"],
                "context": context_info,
                "generation_seed": turn_seed,
                "elapsed_seconds": round(time.perf_counter() - started, 6),
                "human_scores": None,
            })
            history.extend((("user", turn["user"]), ("assistant", response)))
        results.append({
            "id": dialogue["id"],
            "category": dialogue.get("category", "uncategorized"),
            "turns": turns_out,
        })
    report = {
        "format_version": 1,
        "checkpoint": str(checkpoint_path),
        "tokenizer": str(tokenizer_path),
        "dialogues_source": str(dialogues_path),
        "seed": seed,
        "sampling": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "min_new_tokens": min_new_tokens,
            "chat_format": True,
        },
        "dialogue_count": len(results),
        "turn_count": sum(len(item["turns"]) for item in results),
        "model_context_window_tokens": int(model.config.block_size),
        "turns_with_prompt_truncation": sum(
            1 for item in results for turn in item["turns"] if turn["context"]["truncated"]
        ),
        "elapsed_seconds": round(time.perf_counter() - started_all, 3),
        "results": results,
        "warning": "This report contains exact generations only. Human continuity, relevance, factuality, and instruction-following scores have not been assigned.",
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dialogues", default="MULTITURN_EVALUATION.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--min-new-tokens", type=int, default=12)
    args = parser.parse_args()
    report = evaluate_dialogues(
        args.dialogues, args.checkpoint, args.tokenizer, args.output,
        args.max_new_tokens, args.temperature, args.top_k, args.seed,
        args.min_new_tokens,
    )
    print(f'Saved {report["dialogue_count"]} dialogues / {report["turn_count"]} turns to {args.output}')


if __name__ == "__main__":
    main()
