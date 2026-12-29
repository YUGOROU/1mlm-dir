"""Model configuration for the 1M Looped Transformer (design doc section 2).

Candidate configuration from the design doc:
  vocab 2,048 / hidden 128 / FFN intermediate 256 / 4 heads / RoPE /
  SwiGLU / RMSNorm / tied input-output embedding /
  Prelude 1 + Recurrent 2 (x R iterations) + Coda 1.

With these values the parameter count is ~919K (see params.py), inside the
1M budget that also has to cover WSP fixed weights.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 2048
    hidden_size: int = 128
    intermediate_size: int = 256
    num_heads: int = 4
    num_prelude_layers: int = 1
    num_recurrent_layers: int = 2
    num_coda_layers: int = 1
    iterations: int = 8
    rope_theta: float = 10000.0
    #: Learned per-iteration vectors added to the residual stream before
    #: each recurrent pass. The design doc leaves iteration conditioning
    #: undecided, so it is a flag; the looped-models literature recommends
    #: some form of conditioning.
    iteration_conditioning: bool = True
    #: WSP (docs/wsp-design-v0.1.md): fixed class-structured embedding
    #: geometry for the grammatical marker tokens. Adds zero new
    #: parameters; freezes marker rows of the existing tied embedding.
    wsp_markers: bool = False
    #: WSP: fixed orthogonal per-iteration conditioning schedule instead
    #: of learned-from-zero iter_embed vectors (frozen).
    wsp_iteration_schedule: bool = False
    dropout: float = 0.0
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.iterations < 1:
            raise ValueError("iterations must be >= 1")
        for name in (
            "num_prelude_layers", "num_recurrent_layers", "num_coda_layers"
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def num_unique_layers(self) -> int:
        return (
            self.num_prelude_layers
            + self.num_recurrent_layers
            + self.num_coda_layers
        )

    @property
    def num_computed_layers(self) -> int:
        """Layer-computations per forward pass (recurrent weights are
        reused, so this exceeds num_unique_layers when iterations > 1)."""
        return (
            self.num_prelude_layers
            + self.num_recurrent_layers * self.iterations
            + self.num_coda_layers
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        return cls(**data)
