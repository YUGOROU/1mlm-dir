"""Looped Transformer (design doc section 2).

    tokens -> Prelude (1 layer) -> Recurrent (2 layers x R iterations,
    shared weights) -> Coda (1 layer) -> tied embedding -> logits

R=8 gives 18 layer-computations from 4 unique layers. This does NOT
guarantee the expressiveness of 18 independent layers (design doc note).
WSP fixed weights (docs/wsp-design-v0.1.md) are implemented behind the
config flags wsp_markers / wsp_iteration_schedule; they add zero new
parameters and are counted inside the 1M budget (see params.py).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .modules import RMSNorm, RotaryEmbedding, TransformerLayer
from .wsp import build_fixed_embedding, build_iteration_schedule


class LoopedTransformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rope = RotaryEmbedding(config.head_dim, config.rope_theta)
        self.prelude = nn.ModuleList(
            TransformerLayer(config) for _ in range(config.num_prelude_layers)
        )
        self.recurrent = nn.ModuleList(
            TransformerLayer(config) for _ in range(config.num_recurrent_layers)
        )
        self.coda = nn.ModuleList(
            TransformerLayer(config) for _ in range(config.num_coda_layers)
        )
        if config.iteration_conditioning:
            self.iter_embed = nn.Parameter(
                torch.zeros(config.iterations, config.hidden_size)
            )
        else:
            self.register_parameter("iter_embed", None)
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.apply(self._init_weights)

        # WSP fixed weights (deterministic; reconstructed from config at
        # load time, so persistent=False keeps old checkpoints loadable).
        if config.wsp_markers:
            fixed, mask = build_fixed_embedding(
                config.vocab_size, config.hidden_size
            )
            self.register_buffer("wsp_fixed_embed", fixed, persistent=False)
            self.register_buffer("wsp_content_mask", mask, persistent=False)
        if config.wsp_iteration_schedule and self.iter_embed is not None:
            with torch.no_grad():
                self.iter_embed.copy_(
                    build_iteration_schedule(
                        config.iterations, config.hidden_size
                    )
                )
            self.iter_embed.requires_grad_(False)

    def embedding_weight(self) -> torch.Tensor:
        """The composed tied embedding weight (WSP-aware)."""
        if self.config.wsp_markers:
            return self.wsp_fixed_embed + self.embed.weight * self.wsp_content_mask
        return self.embed.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        w = self.embedding_weight()
        x = F.embedding(idx, w)
        for layer in self.prelude:
            x = layer(x, self.rope)
        for r in range(self.config.iterations):
            if self.iter_embed is not None:
                x = x + self.iter_embed[r]
            for layer in self.recurrent:
                x = layer(x, self.rope)
        for layer in self.coda:
            x = layer(x, self.rope)
        x = self.final_norm(x)
        logits = x @ w.T  # tied input/output embedding

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Greedy/sampled autoregressive generation. idx: (B, T)."""
        self.eval()
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            next_logits = logits[:, -1, :] / max(temperature, 1e-5)
            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if eos_token_id is not None and bool((next_id == eos_token_id).all()):
                break
        return idx
