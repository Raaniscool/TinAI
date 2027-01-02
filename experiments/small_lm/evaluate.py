"""Save deterministic, paired generations for TinAI's prompt set."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from experiments.small_lm.generate import generate_text, load_model


def read_numbered_prompts(path: str | Path) -> list[dict[str, object]]:
    prompts = []
    pattern = re.compile(r"^\s*(\d+)\.\s+(.+?)\s*$")
    in_prompt_section = False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        heading = line.strip()
        if heading == "## 1. Casual conversation":
            in_prompt_section = True
            continue
        if heading == "## Architecture-specific checks":
            break
        if not in_prompt_section:
            continue
        match = pattern.match(line)
        if match:
            prompts.append({"number": int(match.group(1)), "prompt": match.group(2)})
    numbers = [int(item["number"]) for item in prompts]
    if len(numbers) != len(set(numbers)):
        raise ValueError(f"Duplicate prompt numbers in {path}")
    return prompts


def evaluate(
    prompts_path: str | Path,
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    output_path: str | Path,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 17,
    min_new_tokens: int = 12,
    chat_format: bool = False,
) -> dict[str, object]:
    import torch

    model, tokenizer, special = load_model(checkpoint_path, tokenizer_path)
    prompts = read_numbered_prompts(prompts_path)
    if not prompts:
        raise ValueError(f"No numbered prompts found in {prompts_path}")
    results = []
    for item in prompts:
        prompt_number = int(item["number"])
        prompt_seed = (seed + prompt_number * 1_000_003) % (2**63 - 1)
        started = time.perf_counter()
        prompt_text = str(item["prompt"])
        if chat_format:
            prompt_text = f"<|user|>\n{prompt_text}\n<|assistant|>\n"

        # Reset the RNG for each prompt and each decoding mode. This makes
        # generations reproducible and prevents one response consuming another's RNG.
        torch.manual_seed(prompt_seed)
        response = generate_text(
            model, tokenizer, special, prompt_text,
            max_new_tokens, temperature, top_k,
        )
        torch.manual_seed(prompt_seed)
        constrained_response = generate_text(
            model, tokenizer, special, prompt_text,
            max_new_tokens, temperature, top_k, min_new_tokens,
        )
        elapsed = time.perf_counter() - started
        results.append({
            "number": prompt_number,
            "prompt": prompt_text if not chat_format else str(item["prompt"]),
            "generation_seed": prompt_seed,
            "response": response,
            "response_words": len(response.split()),
            "response_min_new_tokens": constrained_response,
            "response_min_new_tokens_words": len(constrained_response.split()),
            "elapsed_seconds": round(elapsed, 6),
            "human_scores": None,
            "factuality": "not_checked",
            "note": "The minimum-length output is diagnostic only; it suppresses EOS for the configured initial token count.",
        })
        print(
            f'{prompt_number:02d}. {item["prompt"]}\n'
            f'    unconstrained: {response}\n'
            f'    min-{min_new_tokens}-tokens: {constrained_response}',
            flush=True,
        )

    report = {
        "format_version": 2,
        "checkpoint": str(checkpoint_path),
        "tokenizer": str(tokenizer_path),
        "prompt_source": str(prompts_path),
        "seed": seed,
        "seed_policy": "seed + prompt_number * 1000003; reset before both decoding modes",
        "model_config": model.config.to_dict(),
        "sampling": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "diagnostic_min_new_tokens": min_new_tokens,
            "chat_format": chat_format,
        },
        "count": len(results),
        "results": results,
        "warning": (
            "Exact generations only. Human relevance, coherence, grammar, "
            "completeness, and factuality scores have not been assigned."
        ),
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prompts",
        default=str(Path(__file__).resolve().parents[2] / "EVALUATION_PROMPTS.md"),
    )
    parser.add_argument("--checkpoint", default="runs/first/model.pt")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--output", default="runs/first/evaluation.json")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--min-new-tokens", type=int, default=12)
    parser.add_argument("--chat-format", action="store_true")
    args = parser.parse_args()
    report = evaluate(
        args.prompts, args.checkpoint, args.tokenizer, args.output,
        args.max_new_tokens, args.temperature, args.top_k, args.seed,
        args.min_new_tokens, args.chat_format,
    )
    print(f'Saved {report["count"]} generations to {args.output}')


if __name__ == "__main__":
    main()
