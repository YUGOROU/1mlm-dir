"""1M Looped Transformer model (design doc section 2).

Parameter counting lives in m1_japanese_lm.model.params (kept out of this
__init__ so `python -m m1_japanese_lm.model.params` runs without import
warnings).
"""

from .config import ModelConfig
from .looped import LoopedTransformer

__all__ = ["ModelConfig", "LoopedTransformer"]
