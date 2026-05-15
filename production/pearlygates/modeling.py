"""Model loading helpers.

No model is loaded at import time; this keeps tests and CLI inspection cheap.
"""

from __future__ import annotations

import warnings
from typing import Any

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
    device = resolve_device(cfg.device)
    dtype = resolve_dtype(cfg.dtype, device)
    loader = cfg.loader.lower()

    if loader == "auto" and cfg.name == "openai/gpt-oss-20b":
        loader = "gpt-oss"
    if loader in {"gpt-oss", "gpt_oss", "gpt-oss-safetensors"}:
        from .gpt_oss import load_gpt_oss_20b

        if cfg.name != "openai/gpt-oss-20b":
            raise ValueError("gpt-oss loader currently supports only openai/gpt-oss-20b")
        return load_gpt_oss_20b(
            device=device,
            dtype=dtype,
            n_layers=cfg.n_layers,
            n_ctx=cfg.n_ctx,
            trust_remote_code=cfg.trust_remote_code,
        )

    if loader == "bridge":
        try:
            from transformer_lens.model_bridge import TransformerBridge
        except ImportError as exc:  # pragma: no cover - only exercised without dependency
            raise RuntimeError("TransformerLens TransformerBridge is unavailable.") from exc

        kwargs: dict[str, Any] = {
            "device": device,
            "dtype": dtype,
            "trust_remote_code": cfg.trust_remote_code,
        }
        if cfg.n_ctx is not None:
            kwargs["n_ctx"] = cfg.n_ctx
        try:
            return TransformerBridge.boot_transformers(cfg.name, **kwargs)
        except ValueError as exc:
            if cfg.n_ctx is None or "Cannot apply n_ctx" not in str(exc):
                raise
            warnings.warn(
                f"{cfg.name} rejected n_ctx={cfg.n_ctx} in TransformerBridge; retrying without n_ctx.",
                RuntimeWarning,
                stacklevel=2,
            )
            kwargs.pop("n_ctx", None)
            return TransformerBridge.boot_transformers(cfg.name, **kwargs)

    try:
        from transformer_lens import HookedTransformer
    except ImportError as exc:  # pragma: no cover - only exercised without dependency
        raise RuntimeError(
            "transformer-lens is not installed. Install with `pip install -e .` or "
            "`pip install transformer-lens`."
        ) from exc

    kwargs: dict[str, Any] = {
        "device": device,
        "dtype": dtype,
        "trust_remote_code": cfg.trust_remote_code,
    }
    if cfg.n_layers is not None:
        kwargs["first_n_layers"] = cfg.n_layers
    if cfg.n_ctx is not None:
        kwargs["n_ctx"] = cfg.n_ctx
    if cfg.no_processing and hasattr(HookedTransformer, "from_pretrained_no_processing"):
        return HookedTransformer.from_pretrained_no_processing(cfg.name, **kwargs)
    return HookedTransformer.from_pretrained(cfg.name, **kwargs)
