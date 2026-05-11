"""Reusable TransformerLens hook functions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch


def _maybe_clone(act: torch.Tensor, clone: bool) -> torch.Tensor:
    return act.clone() if clone else act


def last_pos_full_patch(donor_cache: Any, *, clone: bool = False) -> Callable:
    """Replace the final sequence position at a hook with the donor cache slice."""

    def _hook(act: torch.Tensor, hook) -> torch.Tensor:
        out = _maybe_clone(act, clone)
        donor = donor_cache[hook.name].to(device=out.device, dtype=out.dtype)
        out[:, -1, ...] = donor[:, -1, ...]
        return out

    return _hook


def last_pos_head_z_patch(donor_cache: Any, head: int, *, clone: bool = False) -> Callable:
    """Replace one attention-head z vector at the final sequence position."""

    def _hook(act: torch.Tensor, hook) -> torch.Tensor:
        out = _maybe_clone(act, clone)
        donor = donor_cache[hook.name].to(device=out.device, dtype=out.dtype)
        out[:, -1, head, :] = donor[:, -1, head, :]
        return out

    return _hook


def zero_last_pos(*, clone: bool = False) -> Callable:
    """Zero the final position of a 3D activation such as hook_resid_post."""

    def _hook(act: torch.Tensor, hook) -> torch.Tensor:  # noqa: ARG001 - hook kept for TL signature
        out = _maybe_clone(act, clone)
        out[:, -1, :] = 0
        return out

    return _hook


def frozen_pattern_hooks_from_cache(donor_cache: Any, layers: Sequence[int]) -> list[tuple[str, Callable]]:
    """Build hooks that graft clean attention patterns into a corrupt run.

    For unequal sequence lengths, the shared suffix is patched. This preserves alignment
    at the final token, which is the position scored by the project.
    """

    hooks: list[tuple[str, Callable]] = []
    for layer in layers:
        hook_name = f"blocks.{layer}.attn.hook_pattern"
        reference = donor_cache[hook_name].detach()

        def factory(ref_det: torch.Tensor, layer_ix: int, hk: str) -> Callable:
            def _hook(pattern: torch.Tensor, hook) -> torch.Tensor:
                if hook.name != hk:
                    return pattern
                ref = ref_det.to(device=pattern.device, dtype=pattern.dtype)
                if ref.shape[:-2] != pattern.shape[:-2]:
                    # Batch/head mismatch; leave activation unchanged.
                    return pattern
                m = min(ref.shape[-1], pattern.shape[-1])
                if m <= 0:
                    return pattern
                out = pattern.clone()
                donor_start = ref.shape[-1] - m
                run_start = pattern.shape[-1] - m
                out[:, :, run_start:, run_start:] = ref[:, :, donor_start:, donor_start:]
                return out

            _hook.__name__ = f"frozen_pattern_suffix_patch_L{layer_ix}"
            return _hook

        hooks.append((hook_name, factory(reference, layer, hook_name)))
    return hooks
