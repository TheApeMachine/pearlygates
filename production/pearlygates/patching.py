"""Activation-patching primitives and sweeps."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable, Sequence

import torch

from .hooks import last_pos_full_patch, last_pos_head_z_patch, zero_last_pos
from .metrics import (
    BaselineMetrics,
    BenchmarkOutcome,
    PatchResult,
    jaccard,
    normalized_denoise,
    normalized_denoise_margin,
    normalized_noise,
    normalized_noise_margin,
    nt_nm_sign_conflict,
    robustness_surface_eligible,
)
from .specs import BenchmarkSpec, FalsificationPrompt


def final_residual_layer_idx(model: Any) -> int:
    return int(model.cfg.n_layers) - 1


def token_logit(model: Any, logits: torch.Tensor, token: str) -> float:
    token_id = model.to_single_token(token)
    return float(logits[0, -1, token_id].item())


def validate_single_tokens(model: Any, *tokens: str) -> list[str]:
    bad: list[str] = []
    for tok in tokens:
        try:
            model.to_single_token(tok)
        except Exception:
            bad.append(tok)
    return bad


def baseline_for_logits(
    model: Any,
    clean_logits: torch.Tensor,
    corrupt_logits: torch.Tensor,
    target_token: str,
    distractor_token: str,
) -> BaselineMetrics:
    c_tgt = token_logit(model, clean_logits, target_token)
    r_tgt = token_logit(model, corrupt_logits, target_token)
    c_dst = token_logit(model, clean_logits, distractor_token)
    r_dst = token_logit(model, corrupt_logits, distractor_token)
    return BaselineMetrics(
        clean_tgt=c_tgt,
        corrupt_tgt=r_tgt,
        clean_dist=c_dst,
        corrupt_dist=r_dst,
        clean_margin=c_tgt - c_dst,
        corrupt_margin=r_tgt - r_dst,
    )


def run_clean_corrupt(
    model: Any,
    clean_prompt: str,
    corrupt_prompt: str,
    target_token: str,
    distractor_token: str,
    *,
    names_filter: Any | None = None,
    cache_corrupt: bool = True,
) -> tuple[BaselineMetrics, Any, Any | None, torch.Tensor, torch.Tensor]:
    clean_logits, clean_cache = model.run_with_cache(clean_prompt, names_filter=names_filter)
    if cache_corrupt:
        corrupt_logits, corrupt_cache = model.run_with_cache(corrupt_prompt, names_filter=names_filter)
    else:
        corrupt_logits = model(corrupt_prompt)
        corrupt_cache = None
    baseline = baseline_for_logits(
        model,
        clean_logits,
        corrupt_logits,
        target_token,
        distractor_token,
    )
    return baseline, clean_cache, corrupt_cache, clean_logits, corrupt_logits


def token_id_logit(logits: torch.Tensor, token_id: int) -> float:
    return float(logits[0, -1, token_id].item())


def patch_metrics(
    model: Any,
    patched_logits: torch.Tensor,
    target_token_id: int,
    distractor_token_id: int,
    baseline: BaselineMetrics,
    *,
    direction: str,
) -> tuple[float, float, float, float, float]:
    tgt = token_id_logit(patched_logits, target_token_id)
    dist = token_id_logit(patched_logits, distractor_token_id)
    margin = tgt - dist
    if direction == "denoise":
        nt = normalized_denoise(tgt, baseline.corrupt_tgt, baseline.clean_tgt)
        nm = normalized_denoise_margin(margin, baseline.corrupt_margin, baseline.clean_margin)
    elif direction == "noise":
        nt = normalized_noise(tgt, baseline.corrupt_tgt, baseline.clean_tgt)
        nm = normalized_noise_margin(margin, baseline.corrupt_margin, baseline.clean_margin)
    else:
        raise ValueError(f"unknown patch direction {direction!r}")
    return tgt, dist, margin, nt, nm


def excluding_readout_residual_rows(model: Any, rows: Sequence[PatchResult]) -> list[PatchResult]:
    hi = final_residual_layer_idx(model)
    return [r for r in rows if not (r.layer == hi and "resid_post" in r.site)]


def residual_readout_bound_row(model: Any, rows: Sequence[PatchResult]) -> PatchResult | None:
    hi = final_residual_layer_idx(model)
    for row in rows:
        if row.layer == hi and "resid_post" in row.site:
            return row
    return None


def top_k_scores(rows: Sequence[PatchResult], k: int) -> list[PatchResult]:
    return sorted(rows, key=lambda r: r.score, reverse=True)[:k]


def best_result(rows: Sequence[PatchResult]) -> PatchResult:
    if not rows:
        raise ValueError("empty result list")

    def key(r: PatchResult) -> tuple[int, float, float]:
        finite = int(not math.isnan(r.normalized_effect))
        return (finite, r.normalized_effect if finite else float("-inf"), r.target_logit)

    return max(rows, key=key)


def best_residual_competitive(model: Any, rows: Sequence[PatchResult]) -> PatchResult | None:
    pool = excluding_readout_residual_rows(model, rows)
    return best_result(pool) if pool else None


def sweep_resid_post_denoise(
    model: Any,
    corrupt_prompt: str,
    clean_cache: Any,
    baseline: BaselineMetrics,
    *,
    target_token: str,
    distractor_token: str,
    prompt_label: str | None = None,
    zero_layer: int | None = None,
) -> list[PatchResult]:
    results: list[PatchResult] = []
    base_hooks: list[tuple[str, Any]] = []
    if zero_layer is not None:
        base_hooks.append((f"blocks.{zero_layer}.hook_resid_post", zero_last_pos()))
    target_token_id = model.to_single_token(target_token)
    distractor_token_id = model.to_single_token(distractor_token)
    for layer in range(int(model.cfg.n_layers)):
        if zero_layer is not None and layer == zero_layer:
            continue
        hook_name = f"blocks.{layer}.hook_resid_post"
        logits = model.run_with_hooks(
            corrupt_prompt,
            fwd_hooks=[*base_hooks, (hook_name, last_pos_full_patch(clean_cache))],
        )
        tgt, dist, margin, nt, nm = patch_metrics(
            model,
            logits,
            target_token_id,
            distractor_token_id,
            baseline,
            direction="denoise",
        )
        results.append(
            PatchResult(
                site="hook_resid_post_den",
                layer=layer,
                target_logit=tgt,
                distractor_logit=dist,
                logit_margin=margin,
                normalized_effect=nt,
                normalized_margin_effect=nm,
                prompt_label=prompt_label,
                direction="denoise",
            )
        )
    return results


def sweep_resid_post_noise(
    model: Any,
    clean_prompt: str,
    corrupt_cache: Any,
    baseline: BaselineMetrics,
    *,
    target_token: str,
    distractor_token: str,
    prompt_label: str | None = None,
) -> list[PatchResult]:
    results: list[PatchResult] = []
    target_token_id = model.to_single_token(target_token)
    distractor_token_id = model.to_single_token(distractor_token)
    for layer in range(int(model.cfg.n_layers)):
        hook_name = f"blocks.{layer}.hook_resid_post"
        logits = model.run_with_hooks(
            clean_prompt,
            fwd_hooks=[(hook_name, last_pos_full_patch(corrupt_cache))],
        )
        tgt, dist, margin, nt, nm = patch_metrics(
            model,
            logits,
            target_token_id,
            distractor_token_id,
            baseline,
            direction="noise",
        )
        results.append(
            PatchResult(
                site="hook_resid_post_noise",
                layer=layer,
                target_logit=tgt,
                distractor_logit=dist,
                logit_margin=margin,
                normalized_effect=nt,
                normalized_margin_effect=nm,
                prompt_label=prompt_label,
                direction="noise",
            )
        )
    return results


def sweep_mlp_out_denoise(
    model: Any,
    corrupt_prompt: str,
    clean_cache: Any,
    baseline: BaselineMetrics,
    *,
    target_token: str,
    distractor_token: str,
) -> list[PatchResult]:
    results: list[PatchResult] = []
    target_token_id = model.to_single_token(target_token)
    distractor_token_id = model.to_single_token(distractor_token)
    for layer in range(int(model.cfg.n_layers)):
        hook_name = f"blocks.{layer}.hook_mlp_out"
        logits = model.run_with_hooks(
            corrupt_prompt,
            fwd_hooks=[(hook_name, last_pos_full_patch(clean_cache))],
        )
        tgt, dist, margin, nt, nm = patch_metrics(
            model,
            logits,
            target_token_id,
            distractor_token_id,
            baseline,
            direction="denoise",
        )
        results.append(
            PatchResult(
                site="hook_mlp_out_den",
                layer=layer,
                target_logit=tgt,
                distractor_logit=dist,
                logit_margin=margin,
                normalized_effect=nt,
                normalized_margin_effect=nm,
            )
        )
    return results


def sweep_attn_z_denoise(
    model: Any,
    corrupt_prompt: str,
    clean_cache: Any,
    baseline: BaselineMetrics,
    *,
    target_token: str,
    distractor_token: str,
) -> list[PatchResult]:
    results: list[PatchResult] = []
    target_token_id = model.to_single_token(target_token)
    distractor_token_id = model.to_single_token(distractor_token)
    for layer in range(int(model.cfg.n_layers)):
        hook_name = f"blocks.{layer}.attn.hook_z"
        for head in range(int(model.cfg.n_heads)):
            logits = model.run_with_hooks(
                corrupt_prompt,
                fwd_hooks=[(hook_name, last_pos_head_z_patch(clean_cache, head))],
            )
            tgt, dist, margin, nt, nm = patch_metrics(
                model,
                logits,
                target_token_id,
                distractor_token_id,
                baseline,
                direction="denoise",
            )
            results.append(
                PatchResult(
                    site="hook_z_den",
                    layer=layer,
                    head=head,
                    target_logit=tgt,
                    distractor_logit=dist,
                    logit_margin=margin,
                    normalized_effect=nt,
                    normalized_margin_effect=nm,
                )
            )
    return results


def benchmark_quick(
    model: Any,
    spec: BenchmarkSpec,
    *,
    min_abs_target_gap: float,
) -> BenchmarkOutcome | None:
    bad = validate_single_tokens(model, spec.target_token, spec.distractor_token)
    if bad:
        return None
    baseline, clean_cache, corrupt_cache, _, _ = run_clean_corrupt(
        model,
        spec.clean_prompt,
        spec.corrupt_prompt,
        spec.target_token,
        spec.distractor_token,
    )
    den = sweep_resid_post_denoise(
        model,
        spec.corrupt_prompt,
        clean_cache,
        baseline,
        target_token=spec.target_token,
        distractor_token=spec.distractor_token,
    )
    noise = sweep_resid_post_noise(
        model,
        spec.clean_prompt,
        corrupt_cache,
        baseline,
        target_token=spec.target_token,
        distractor_token=spec.distractor_token,
    )
    best_den = best_residual_competitive(model, den) or best_result(den)
    best_noise = best_residual_competitive(model, noise) or best_result(noise)
    inverted = baseline.corrupt_tgt >= baseline.clean_tgt - 1e-9
    thin = abs(baseline.target_gap) < min_abs_target_gap
    return BenchmarkOutcome(
        benchmark_id=spec.id,
        domain=spec.domain,
        clean_tgt=baseline.clean_tgt,
        corrupt_tgt=baseline.corrupt_tgt,
        margin_clean=baseline.clean_margin,
        margin_corrupt=baseline.corrupt_margin,
        top_den_layer=best_den.layer,
        top_den_norm=best_den.normalized_effect,
        top_den_norm_margin=best_den.normalized_margin_effect,
        top_noise_layer=best_noise.layer,
        top_noise_norm=best_noise.normalized_effect,
        top_noise_norm_margin=best_noise.normalized_margin_effect,
        thin_gap_warn=thin,
        inverted_gap=inverted,
        denoise_nt_nm_conflict=nt_nm_sign_conflict(
            best_den.normalized_effect,
            best_den.normalized_margin_effect,
        ),
        noise_nt_nm_conflict=nt_nm_sign_conflict(
            best_noise.normalized_effect,
            best_noise.normalized_margin_effect,
        ),
    )


@dataclass(frozen=True)
class RobustnessSummary:
    eligible_labels: list[str]
    skipped_labels: list[str]
    mean_pairwise_jaccard: float
    consensus_layers: list[int]
    majority_layers: list[int]


def explanation_robustness(
    model: Any,
    label_to_results: dict[str, Sequence[PatchResult]],
    surface_targets: dict[str, tuple[float, float]],
    *,
    k: int,
    min_abs_target_gap: float,
) -> RobustnessSummary:
    eligible: list[str] = []
    skipped: list[str] = []
    for label, (clean_tgt, corrupt_tgt) in surface_targets.items():
        if label not in label_to_results:
            continue
        if robustness_surface_eligible(
            clean_tgt,
            corrupt_tgt,
            min_abs_gap=min_abs_target_gap,
        ):
            eligible.append(label)
        else:
            reason = "corrupt_tgt>=clean_tgt" if corrupt_tgt >= clean_tgt - 1e-9 else f"|gap|<{min_abs_target_gap}"
            skipped.append(f"{label} ({reason})")
    sets: dict[str, set[int]] = {}
    for label in eligible:
        pool = excluding_readout_residual_rows(model, label_to_results[label])
        sets[label] = {r.layer for r in top_k_scores(pool, k)}
    pairs = list(combinations(eligible, 2))
    mean_j = sum(jaccard(sets[a], sets[b]) for a, b in pairs) / max(len(pairs), 1)
    consensus = set.intersection(*sets.values()) if sets else set()
    all_layers = set().union(*sets.values()) if sets else set()
    majority = {
        layer for layer in all_layers if sum(1 for s in sets.values() if layer in s) > len(eligible) / 2
    }
    return RobustnessSummary(
        eligible_labels=eligible,
        skipped_labels=skipped,
        mean_pairwise_jaccard=mean_j,
        consensus_layers=sorted(consensus),
        majority_layers=sorted(majority),
    )


def dominant_layer_histograms(outcomes: Iterable[BenchmarkOutcome], *, min_abs_target_gap: float) -> tuple[Counter, Counter]:
    eligible = [
        row
        for row in outcomes
        if robustness_surface_eligible(row.clean_tgt, row.corrupt_tgt, min_abs_gap=min_abs_target_gap)
    ]
    return Counter(row.top_den_layer for row in eligible), Counter(row.top_noise_layer for row in eligible)
