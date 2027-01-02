"""Small causal decoder-only Transformer used by the TinAI experiment."""
from __future__ import annotations

from dataclasses import asdict, dataclass

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:  # Keep data preparation usable without the optional ML stack.
    torch = None
    nn = None
    F = None


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    block_size: int = 256
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.05
    bias: bool = True

    def validate(self) -> None:
        if self.vocab_size < 8:
            raise ValueError("vocab_size must be at least 8")
        if min(self.block_size, self.n_layer, self.n_head, self.n_embd) <= 0:
            raise ValueError("Model dimensions must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


if torch is not None:
    class CausalSelfAttention(nn.Module):
        def __init__(self, config: ModelConfig) -> None:
            super().__init__()
            self.n_head = config.n_head
            self.head_dim = config.n_embd // config.n_head
            self.dropout = config.dropout
            self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
            self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
            self.resid_dropout = nn.Dropout(config.dropout)

        def forward(self, x):
            batch, length, channels = x.shape
            q, k, v = self.qkv(x).split(channels, dim=2)
            q = q.view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
            k = k.view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
            v = v.view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
            attended = F.scaled_dot_product_attention(
                q, k, v,
                is_causal=True,
                dropout_p=self.dropout if self.training else 0.0,
            )
            attended = attended.transpose(1, 2).contiguous().view(batch, length, channels)
            return self.resid_dropout(self.proj(attended))


    class FeedForward(nn.Module):
        def __init__(self, config: ModelConfig) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias),
                nn.GELU(),
                nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias),
                nn.Dropout(config.dropout),
            )

        def forward(self, x):
            return self.net(x)


    class TransformerBlock(nn.Module):
        def __init__(self, config: ModelConfig) -> None:
            super().__init__()
            self.ln_1 = nn.LayerNorm(config.n_embd)
            self.attn = CausalSelfAttention(config)
            self.ln_2 = nn.LayerNorm(config.n_embd)
            self.mlp = FeedForward(config)

        def forward(self, x):
            x = x + self.attn(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
            return x


    class TinyGPT(nn.Module):
        """Pre-LayerNorm causal LM with tied token and output embeddings."""

        def __init__(self, config: ModelConfig) -> None:
            super().__init__()
            config.validate()
            self.config = config
            self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
            self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
            self.dropout = nn.Dropout(config.dropout)
            self.blocks = nn.ModuleList(
                [TransformerBlock(config) for _ in range(config.n_layer)]
            )
            self.final_norm = nn.LayerNorm(config.n_embd)
            self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
            self.lm_head.weight = self.token_embedding.weight
            self.apply(self._init_weights)
            # Re-tie after recursive initialization in case module traversal changes.
            self.lm_head.weight = self.token_embedding.weight

        @staticmethod
        def _init_weights(module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        def forward(self, input_ids):
            if input_ids.ndim != 2:
                raise ValueError("input_ids must have shape [batch, sequence]")
            batch, length = input_ids.shape
            if length > self.config.block_size:
                raise ValueError(
                    f"Sequence length {length} exceeds block size {self.config.block_size}"
                )
            positions = torch.arange(length, device=input_ids.device)
            x = self.token_embedding(input_ids) + self.position_embedding(positions)[None, :, :]
            x = self.dropout(x)
            for block in self.blocks:
                x = block(x)
            return self.lm_head(self.final_norm(x))

        @torch.no_grad()
        def generate(
            self,
            input_ids,
            max_new_tokens: int = 80,
            min_new_tokens: int = 0,
            temperature: float = 0.8,
            top_k: int | None = 40,
            eos_token_id: int | None = None,
            forbidden_token_ids: list[int] | None = None,
        ):
            if temperature <= 0:
                raise ValueError("temperature must be greater than zero")
            if max_new_tokens < 0:
                raise ValueError("max_new_tokens cannot be negative")
            if min_new_tokens < 0 or min_new_tokens > max_new_tokens:
                raise ValueError("min_new_tokens must be between zero and max_new_tokens")
            self.eval()
            for step_index in range(max_new_tokens):
                context = input_ids[:, -self.config.block_size:]
                logits = self(context)[:, -1, :] / temperature
                if eos_token_id is not None and step_index < min_new_tokens:
                    if 0 <= eos_token_id < logits.size(-1):
                        logits[:, eos_token_id] = float("-inf")
                if forbidden_token_ids:
                    valid_forbidden = [
                        token_id for token_id in forbidden_token_ids
                        if 0 <= token_id < logits.size(-1)
                    ]
                    if valid_forbidden:
                        logits[:, valid_forbidden] = float("-inf")
                if top_k is not None:
                    count = min(max(1, int(top_k)), logits.size(-1))
                    cutoff = torch.topk(logits, count, dim=-1).values[:, -1, None]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                probabilities = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
                input_ids = torch.cat((input_ids, next_token), dim=1)
                if eos_token_id is not None and bool((next_token == eos_token_id).all()):
                    break
            return input_ids


    def parameter_count(model: nn.Module) -> int:
        return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


else:
    class TinyGPT:  # pragma: no cover - exercised only when torch is absent.
        def __init__(self, *args, **kwargs) -> None:
            raise ModuleNotFoundError(
                "PyTorch is required for the language model. Install experiments/small_lm/requirements.txt."
            )

    def parameter_count(model) -> int:  # pragma: no cover
        raise ModuleNotFoundError("PyTorch is required for parameter_count.")


def make_model(config: ModelConfig):
    if torch is None:
        raise ModuleNotFoundError("PyTorch is required. See experiments/small_lm/README.md.")
    return TinyGPT(config)
