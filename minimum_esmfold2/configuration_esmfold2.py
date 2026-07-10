"""Backward-compatible import shim for the renamed config module."""

from .configs import (
    AtomAttentionConfig,
    ConfidenceHeadConfig,
    DiffusionConditioningConfig,
    ESMFold2Config,
    FoldingTrunkConfig,
    InputConfig,
    LMEncoderConfig,
    MSAEncoderConfig,
    ParcaeConfig,
    StructureHeadConfig,
)

__all__ = [
    "AtomAttentionConfig",
    "ConfidenceHeadConfig",
    "DiffusionConditioningConfig",
    "ESMFold2Config",
    "FoldingTrunkConfig",
    "InputConfig",
    "LMEncoderConfig",
    "MSAEncoderConfig",
    "ParcaeConfig",
    "StructureHeadConfig",
]
