"""TEM-inspired Shared Structural Latent Basis + Explicit NSR Rule Layer."""

from .data import (
    load_nations,
    load_kinships,
    build_inductive_family_benchmark,
    build_inductive_clan_benchmark,
)
from .eval_utils import (
    build_filter_known,
    evaluate_filtered_tail,
    compute_model_memory,
)
from .tem_latent_nsr import (
    NSRBaseline,
    SDMNSR,
    TEMLatentNSR,
    TEMConfig,
)

__all__ = [
    "load_nations",
    "load_kinships",
    "build_inductive_family_benchmark",
    "build_inductive_clan_benchmark",
    "build_filter_known",
    "evaluate_filtered_tail",
    "compute_model_memory",
    "NSRBaseline",
    "SDMNSR",
    "TEMLatentNSR",
    "TEMConfig",
]
