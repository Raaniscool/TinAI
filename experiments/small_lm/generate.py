"""Generate text locally from a saved TinAI small-LM checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

try:
    import torch
    from tokenizers import Tokenizer
except ImportError as exc:
    torch = None
    Tokenizer = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

from experiments.small_lm.model import ModelConfig, TinyGPT


def load_model(checkpoint_path: str | Path, tokenizer_path: str | Path):
    if torch is None or Tokenizer is None:
        raise ModuleNotFoundError(
            "Install experiments/small_lm/requirements.txt before generating."
        ) from _IMPORT_ERROR
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    config = ModelConfig(**checkpoint["model_config"])
    model = TinyGPT(config)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    metadata = tokenizer_path.with_name("tokenizer_config.json")
    special = __import__("json").loads(metadata.read_text(encoding="utf-8"))["special_tokens"]
    return model, tokenizer, special


def generate_text(
    model,
    tokenizer,
    special_tokens: dict[str, int],
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int = 40,
) -> str:
    prefix = [int(special_tokens["[BOS]"]), *tokenizer.encode(prompt).ids]
    input_ids = torch.tensor([prefix], dtype=torch.long)
    generated = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eos_token_id=int(special_tokens["[EOS]"]),
    )[0].tolist()
    new_tokens = generated[len(prefix):]
    eos = int(special_tokens["[EOS]"])
    if eos in new_tokens:
        new_tokens = new_tokens[:new_tokens.index(eos)]
    return tokenizer.decode(new_tokens).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--checkpoint", default="runs/first/model.pt")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()
    model, tokenizer, special = load_model(args.checkpoint, args.tokenizer)
    print(generate_text(
        model, tokenizer, special, args.prompt,
        args.max_new_tokens, args.temperature, args.top_k,
    ))


if __name__ == "__main__":
    main()
