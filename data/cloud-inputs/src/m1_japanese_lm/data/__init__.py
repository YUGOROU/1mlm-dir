"""Learning-data generation (Track A sampler and dataset records).

CLI: uv run python -m m1_japanese_lm.data --out-dir ... (see __main__.py).
"""

from .records import (
    make_record,
    meaning_from_dict,
    meaning_key,
    meaning_to_dict,
)
from .sampler import MeaningSampler, SamplerConfig

__all__ = [
    "MeaningSampler",
    "SamplerConfig",
    "make_record",
    "meaning_to_dict",
    "meaning_from_dict",
    "meaning_key",
]
