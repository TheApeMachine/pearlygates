"""Reusable TransformerLens hook functions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch


import warnings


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
                    warnings.warn(f"frozen_pattern_hook batch/head mismatch at {hk}: ref {ref.shape} vs pattern {pattern.shape}", RuntimeWarning, stacklevel=2)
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


def suffix_sequence_patch_from_cache(
    donor_cache: Any,
    hook_name: str,
    *,
    seq_dim: int = 1,
    final_only: bool = False,
) -> Callable:
    """Patch a suffix-aligned sequence activation from a donor cache.

    TransformerLens attention hooks such as hook_q, hook_k, hook_v, and hook_z
    have shape [batch, pos, head, d_head]. Clean and corrupt prompts may have
    different lengths, so this patches the shared suffix rather than assuming
    absolute token positions match.
    """

    reference = donor_cache[hook_name].detach()

    def _hook(act: torch.Tensor, hook) -> torch.Tensor:
        if hook.name != hook_name:
            return act
        ref = reference.to(device=act.device, dtype=act.dtype)
        if ref.ndim != act.ndim:
            warnings.warn(
                f"suffix_sequence_patch rank mismatch at {hook_name}: ref {ref.shape} vs activation {act.shape}",
                RuntimeWarning,
                stacklevel=2,
            )
            return act
        seq = seq_dim if seq_dim >= 0 else act.ndim + seq_dim
        if seq < 0 or seq >= act.ndim:
            warnings.warn(f"suffix_sequence_patch invalid seq_dim={seq_dim} at {hook_name}", RuntimeWarning, stacklevel=2)
            return act
        for dim, (ref_size, act_size) in enumerate(zip(ref.shape, act.shape, strict=True)):
            if dim != seq and ref_size != act_size:
                warnings.warn(
                    f"suffix_sequence_patch non-sequence mismatch at {hook_name}: ref {ref.shape} vs activation {act.shape}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return act
        if act.shape[seq] <= 0 or ref.shape[seq] <= 0:
            return act
        out = act.clone()
        ref_slice = [slice(None)] * act.ndim
        act_slice = [slice(None)] * act.ndim
        if final_only:
            ref_slice[seq] = slice(ref.shape[seq] - 1, ref.shape[seq])
            act_slice[seq] = slice(act.shape[seq] - 1, act.shape[seq])
        else:
            width = min(ref.shape[seq], act.shape[seq])
            ref_slice[seq] = slice(ref.shape[seq] - width, ref.shape[seq])
            act_slice[seq] = slice(act.shape[seq] - width, act.shape[seq])
        out[tuple(act_slice)] = ref[tuple(ref_slice)]
        return out

    _hook.__name__ = f"suffix_sequence_patch_{hook_name.replace('.', '_')}"
    return _hook
