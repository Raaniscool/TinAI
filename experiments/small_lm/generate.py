"""Generate text locally from a saved TinAI small-LM checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import json
import sys

try:
    import torch
except ImportError as exc:
    torch = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

try:
    from tokenizers import Tokenizer
except ImportError as exc:
    Tokenizer = None
    _TOKENIZERS_IMPORT_ERROR = exc
else:
    _TOKENIZERS_IMPORT_ERROR = None

from experiments.small_lm.model import ModelConfig, TinyGPT


def load_model(checkpoint_path: str | Path, tokenizer_path: str | Path):
    checkpoint_path = Path(checkpoint_path)
    tokenizer_path = Path(tokenizer_path)
    if torch is None:
        raise ModuleNotFoundError("PyTorch is required for generation.") from _TORCH_IMPORT_ERROR
    if Tokenizer is None:
        raise ModuleNotFoundError("Install experiments/small_lm/requirements.txt.") from _TOKENIZERS_IMPORT_ERROR
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    config = ModelConfig(**checkpoint["model_config"])
    model = TinyGPT(config)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    metadata = tokenizer_path.with_name("tokenizer_config.json")
    special = json.loads(metadata.read_text(encoding="utf-8"))["special_tokens"]
    return model, tokenizer, special


def generate_text(
    model,
    tokenizer,
    special_tokens: dict[str, int],
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int = 40,
    min_new_tokens: int = 0,
) -> str:
    prefix = [int(special_tokens["[BOS]"]), *tokenizer.encode(prompt).ids]
    input_ids = torch.tensor([prefix], dtype=torch.long)
    generated = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eos_token_id=int(special_tokens["[EOS]"]),
        forbidden_token_ids=[
            int(special_tokens["[PAD]"]),
            int(special_tokens["[UNK]"]),
            int(special_tokens["[BOS]"]),
        ],
    )[0].tolist()
    new_tokens = generated[len(prefix):]
    eos = int(special_tokens["[EOS]"])
    if eos in new_tokens:
        new_tokens = new_tokens[:new_tokens.index(eos)]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--checkpoint", default="runs/first/model.pt")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--min-new-tokens", type=int, default=0)
    parser.add_argument(
        "--chat", action="store_true",
        help="Format the prompt as a user turn and begin an assistant turn.",
    )
    args = parser.parse_args()
    model, tokenizer, special = load_model(args.checkpoint, args.tokenizer)
    prompt = (
        f"<|user|>\\n{args.prompt}\\n<|assistant|>\\n"
        if args.chat else args.prompt
    )
    print(generate_text(
        model, tokenizer, special, prompt,
        args.max_new_tokens, args.temperature, args.top_k, args.min_new_tokens,
    ))


if __name__ == "__main__":
    main()
