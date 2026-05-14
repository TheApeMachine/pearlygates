"""Model loading helpers.

No model is loaded at import time; this keeps tests and CLI inspection cheap.
"""

from __future__ import annotations

from typing import Any

import warnings

import torch

from .config import ModelConfig


def preferred_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_device(device: str) -> str:
    resolved = preferred_device() if device == "auto" else device
    if resolved == "mps":
        warnings.warn(
            "MPS device selected. MPS support is provisional and may have numerical stability issues "
            "with certain operations. Prefer CPU or CUDA for final claims/results.",
            RuntimeWarning,
            stacklevel=2,
        )
    return resolved


def resolve_dtype(dtype: str, device: str) -> torch.dtype:
    if dtype == "auto":
        return torch.float16 if device in {"cuda", "mps"} else torch.float32
    aliases = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return aliases[dtype.lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype {dtype!r}; use auto/fp16/bf16/fp32") from exc


def load_hooked_transformer(cfg: ModelConfig):
    try:
        from transformer_lens import HookedTransformer
    except ImportError as exc:  # pragma: no cover - only exercised without dependency
        raise RuntimeError(
            "transformer-lens is not installed. Install with `pip install -e .` or "
            "`pip install transformer-lens`."
        ) from exc

    device = resolve_device(cfg.device)
    dtype = resolve_dtype(cfg.dtype, device)
    kwargs: dict[str, Any] = {
        "device": device,
        "dtype": dtype,
        "trust_remote_code": cfg.trust_remote_code,
    }
    if cfg.no_processing and hasattr(HookedTransformer, "from_pretrained_no_processing"):
        return HookedTransformer.from_pretrained_no_processing(cfg.name, **kwargs)
    return HookedTransformer.from_pretrained(cfg.name, **kwargs)
