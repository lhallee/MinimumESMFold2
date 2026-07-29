"""Minimal Hugging Face-compatible ESMFold2-Fast implementation."""

from .configs import ESMFold2Config
from .modeling_esmc import ESMCConfig, ESMCModel
from .modeling_esmfold2 import ESMFold2Model
from .protein_features import prepare_protein_features


def register_with_transformers() -> None:
    """Register this local implementation with Hugging Face auto classes."""
    from transformers import AutoConfig, AutoModel

    AutoConfig.register(
        ESMFold2Config.model_type,
        ESMFold2Config,
        exist_ok=True,
    )
    AutoConfig.register(ESMCConfig.model_type, ESMCConfig, exist_ok=True)
    AutoModel.register(
        ESMFold2Config,
        ESMFold2Model,
        exist_ok=True,
    )
    AutoModel.register(ESMCConfig, ESMCModel, exist_ok=True)


__all__ = [
    "ESMFold2Config",
    "ESMFold2Model",
    "ESMCConfig",
    "ESMCModel",
    "prepare_protein_features",
    "register_with_transformers",
]
