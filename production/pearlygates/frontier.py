"""Frontier-style probes: contrast subspaces, toy SAE transfer, fingerprint drift."""

from __future__ import annotations

import math
import random
import re
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn

from .hooks import last_pos_full_patch, zero_last_pos
from .metrics import (
    BaselineMetrics,
    PatchResult,
    earth_mover_distance_1d,
    effective_support,
    kl_divergence,
    normalized_entropy,
    positive_score_distribution,
    transfer_efficiency,
)
from .patching import baseline_for_logits, patch_metrics, token_logit, top_k_scores


@dataclass(frozen=True)
class SubspacePatchResult:
    layer: int
    rank: int
    full_nt: float
    full_nm: float
    subspace_nt: float
    subspace_nm: float
    transfer_nt: float = field(init=False)
    transfer_nm: float = field(init=False)
    random_nt_mean: float | None = None
    random_nt_sd: float | None = None
    random_nm_mean: float | None = None
    random_nm_sd: float | None = None
    empirical_nt_mean: float | None = None
    empirical_nt_sd: float | None = None
    empirical_nm_mean: float | None = None
    empirical_nm_sd: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "transfer_nt", transfer_efficiency(self.subspace_nt, self.full_nt))
        object.__setattr__(self, "transfer_nm", transfer_efficiency(self.subspace_nm, self.full_nm))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RankScalingResult:
    layer: int
    requested_rank: int
    rank: int
    n_fit: int
    full_nt: float
    full_nm: float
    subspace_nt: float
    subspace_nm: float
    random_nt_mean: float | None = None
    random_nt_sd: float | None = None
    random_nm_mean: float | None = None
    random_nm_sd: float | None = None
    cumulative_energy: float = float("nan")
    spectral_effective_rank: float = float("nan")
    participation_rank: float = float("nan")
    transfer_nt: float = field(init=False)
    transfer_nm: float = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "transfer_nt", transfer_efficiency(self.subspace_nt, self.full_nt))
        object.__setattr__(self, "transfer_nm", transfer_efficiency(self.subspace_nm, self.full_nm))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SharedLocalDecompositionResult:
    layer: int
    shared_rank: int
    n_surfaces: int
    dim: int
    shared_energy_fraction: float
    local_energy_fraction: float
    mean_subspace_alignment: float
    residual_pairwise_abs_cos_mean: float
    residual_norm_mean: float
    residual_norm_sd: float
    singular_value_energy: list[float]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LayerProfileResult:
    label: str
    n_layers: int
    active_layers: int
    peak_layer: int
    peak_mass: float
    mean_layer: float
    layer_sd: float
    entropy: float
    normalized_entropy: float
    effective_layers: float
    top3_mass: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LayerProfileDistance:
    left_label: str
    right_label: str
    symmetric_kl: float
    earth_mover: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LatentTransferResult:
    layer: int
    latent_dim: int
    steps: int
    topk: int
    nt: float
    nm: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FingerprintAttackResult:
    baseline_layer: int
    shifted_layer: int
    drift: int
    mutated_corrupt_prompt: str
    mutant_target_logit: float
    mutant_margin: float
    shifted_patch_nt: float
    shifted_patch_nm: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CrossDomainTransferResult:
    fit_domain: str
    test_id: str
    test_domain: str
    layer: int
    rank: int
    n_fit: int
    full_nt: float
    full_nm: float
    subspace_nt: float
    subspace_nm: float
    transfer_nt: float
    transfer_nm: float
    random_nt_mean: float | None
    random_nt_sd: float | None
    random_nm_mean: float | None
    random_nm_sd: float | None
    empirical_nt_mean: float | None
    empirical_nt_sd: float | None
    empirical_nm_mean: float | None
    empirical_nm_sd: float | None
    clean_target_gap: float
    clean_margin_gap: float
    fit_domains: str = ""
    n_fit_domains: int = 1
    random_nt_gap: float = field(init=False)
    random_nm_gap: float = field(init=False)
    random_nt_z: float = field(init=False)
    random_nm_z: float = field(init=False)
    empirical_nt_gap: float = field(init=False)
    empirical_nm_gap: float = field(init=False)
    empirical_nt_z: float = field(init=False)
    empirical_nm_z: float = field(init=False)
    skipped_reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "random_nt_gap", finite_difference(self.subspace_nt, self.random_nt_mean))
        object.__setattr__(self, "random_nm_gap", finite_difference(self.subspace_nm, self.random_nm_mean))
        object.__setattr__(self, "random_nt_z", finite_z_score(self.subspace_nt, self.random_nt_mean, self.random_nt_sd))
        object.__setattr__(self, "random_nm_z", finite_z_score(self.subspace_nm, self.random_nm_mean, self.random_nm_sd))
        object.__setattr__(self, "empirical_nt_gap", finite_difference(self.subspace_nt, self.empirical_nt_mean))
        object.__setattr__(self, "empirical_nm_gap", finite_difference(self.subspace_nm, self.empirical_nm_mean))
        object.__setattr__(self, "empirical_nt_z", finite_z_score(self.subspace_nt, self.empirical_nt_mean, self.empirical_nt_sd))
        object.__setattr__(self, "empirical_nm_z", finite_z_score(self.subspace_nm, self.empirical_nm_mean, self.empirical_nm_sd))
        if not self.fit_domains:
            object.__setattr__(self, "fit_domains", self.fit_domain)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CrossDomainAggregateResult:
    fit_domain: str
    fit_domains: str
    test_domain: str
    n_total: int
    n_eligible: int
    n_skipped: int
    n_fit: int
    n_fit_domains: int
    rank: int
    mean_clean_target_gap: float
    mean_transfer_nt: float
    mean_transfer_nm: float
    mean_subspace_nt: float
    mean_random_nt: float
    mean_random_nt_gap: float
    mean_random_nt_z: float
    mean_empirical_nt: float
    mean_empirical_nt_gap: float
    mean_empirical_nt_z: float
    mean_full_nt: float
    mean_full_nm: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LayerBandRerouteResult:
    band_label: str
    ablated_layers: str
    ablated_count: int
    best_layer: int
    best_nt: float
    best_nm: float
    profile_entropy: float
    profile_effective_layers: float
    profile_top3_mass: float
    ablated_target_logit: float
    ablated_margin: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LayerBandRescueResult:
    band_label: str
    ablated_layers: str
    ablated_count: int
    rescue_label: str
    rescue_layers: str
    rescue_mode: str
    rank: int
    target_logit: float
    distractor_logit: float
    logit_margin: float
    nt: float
    nm: float
    surface_id: str = ""
    surface_domain: str = ""
    focal_layer: int = -1

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def contrast_basis_rows(delta_columns: Sequence[torch.Tensor], *, rank: int, eps: float = 1e-6) -> torch.Tensor:
    if not delta_columns:
        raise ValueError("delta_columns is empty")
    x = torch.stack([v.reshape(-1).float() for v in delta_columns], dim=1)
    u, _, _ = torch.linalg.svd(x, full_matrices=False)
    rr = max(1, min(int(rank), int(u.shape[0]), int(u.shape[1])))
    rows = u[:, :rr].T.contiguous()
    rows = rows / torch.clamp(torch.norm(rows, dim=1, keepdim=True), min=eps)
    return rows.detach().cpu()


def random_row_orthonormal_basis(*, dim: int, rank: int, generator: torch.Generator, eps: float = 1e-6) -> torch.Tensor:
    rr = max(1, min(int(rank), int(dim)))
    x = torch.randn(rr, dim, generator=generator, dtype=torch.float32)
    q, _ = torch.linalg.qr(x.T, mode="reduced")
    rows = q.T[:rr].contiguous()
    rows = rows / torch.clamp(torch.norm(rows, dim=1, keepdim=True), min=eps)
    return rows.detach().cpu()


def finite_mean_sd(values: Sequence[float]) -> tuple[float | None, float | None]:
    finite = [float(v) for v in values if not math.isnan(float(v))]
    if not finite:
        return None, None
    if len(finite) == 1:
        return statistics.mean(finite), 0.0
    return statistics.mean(finite), statistics.stdev(finite)


def finite_value(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def finite_difference(left: float | None, right: float | None) -> float:
    left_value = finite_value(left)
    right_value = finite_value(right)
    if left_value is None or right_value is None:
        return float("nan")
    return left_value - right_value


def finite_z_score(value: float | None, mean: float | None, sd: float | None) -> float:
    value_f = finite_value(value)
    mean_f = finite_value(mean)
    sd_f = finite_value(sd)
    if value_f is None or mean_f is None or sd_f is None or sd_f <= 1e-12:
        return float("nan")
    return (value_f - mean_f) / sd_f


def finite_mean(values: Sequence[float | None]) -> float:
    finite = [float(v) for v in values if finite_value(v) is not None]
    return statistics.mean(finite) if finite else float("nan")


def singular_rank_metrics(singular_values: torch.Tensor, *, eps: float = 1e-12) -> tuple[list[float], float, float]:
    energy = singular_values.float() * singular_values.float()
    total = float(energy.sum().item())
    if total <= eps:
        return [], float("nan"), float("nan")
    weights = energy / total
    cumulative = torch.cumsum(weights, dim=0)
    entropy_rank = math.exp(-sum(float(w.item()) * math.log(float(w.item())) for w in weights if float(w.item()) > eps))
    participation = 1.0 / sum(float(w.item()) ** 2 for w in weights if float(w.item()) > eps)
    return [float(v.item()) for v in cumulative], float(entropy_rank), float(participation)


def normalize_cross_domain_fit_groups(
    fit_domains: Sequence[str],
    fit_domain_groups: Sequence[Sequence[str]] | None = None,
) -> list[tuple[str, list[str]]]:
    groups: list[tuple[str, list[str]]] = []
    seen: set[tuple[str, ...]] = set()

    def add(domains: Sequence[str]) -> None:
        clean = [str(domain).strip() for domain in domains if str(domain).strip()]
        if not clean:
            return
        key = tuple(dict.fromkeys(clean))
        if key in seen:
            return
        seen.add(key)
        groups.append(("+".join(key), list(key)))

    for domain in fit_domains:
        add([domain])
    for domains in fit_domain_groups or []:
        add(domains)
    return groups


def collect_residual_deltas(model: Any, layers: Sequence[int], prompt_pairs: Sequence[tuple[str, str]]) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for clean_prompt, corrupt_prompt in prompt_pairs:
        _, clean_cache = model.run_with_cache(clean_prompt)
        _, corrupt_cache = model.run_with_cache(corrupt_prompt)
        for layer in layers:
            hook_name = f"blocks.{layer}.hook_resid_post"
            delta = clean_cache[hook_name][:, -1, :].detach().float() - corrupt_cache[hook_name][:, -1, :].detach().float()
            out.append(delta.reshape(-1).cpu())
    return out


def per_pair_unit_deltas_lastpos(model: Any, layer: int, prompt_pairs: Sequence[tuple[str, str]]) -> list[torch.Tensor]:
    hook_name = f"blocks.{layer}.hook_resid_post"
    out: list[torch.Tensor] = []
    for clean_prompt, corrupt_prompt in prompt_pairs:
        _, clean_cache = model.run_with_cache(clean_prompt)
        _, corrupt_cache = model.run_with_cache(corrupt_prompt)
        delta = (clean_cache[hook_name][:, -1, :] - corrupt_cache[hook_name][:, -1, :]).reshape(-1).float().cpu()
        out.append((delta / torch.clamp(torch.norm(delta), min=1e-9)).detach())
    return out


def pairwise_abs_cosines(vecs: Sequence[torch.Tensor]) -> list[tuple[int, int, float]]:
    rows: list[tuple[int, int, float]] = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            rows.append((i, j, float(torch.dot(vecs[i], vecs[j]).abs().item())))
    return rows


def shared_local_decomposition_from_deltas(
    delta_vecs: Sequence[torch.Tensor],
    *,
    layer: int,
    shared_rank: int = 1,
    eps: float = 1e-9,
) -> SharedLocalDecompositionResult:
    if not delta_vecs:
        raise ValueError("delta_vecs is empty")
    x = torch.stack([v.reshape(-1).float().cpu() for v in delta_vecs], dim=0)
    n_surfaces, dim = int(x.shape[0]), int(x.shape[1])
    rank = max(1, min(int(shared_rank), n_surfaces, dim))
    _, singular_values, vh = torch.linalg.svd(x, full_matrices=False)
    q_rows = vh[:rank, :].contiguous()
    projection = (x @ q_rows.T) @ q_rows
    residual = x - projection

    norm_sq = torch.clamp(torch.sum(x * x, dim=1), min=eps)
    proj_sq = torch.sum(projection * projection, dim=1)
    shared_fractions = torch.clamp(proj_sq / norm_sq, min=0.0, max=1.0)
    residual_norms = torch.norm(residual, dim=1)

    residual_units = [
        (row / torch.clamp(torch.norm(row), min=eps)).detach()
        for row in residual
        if float(torch.norm(row).item()) > eps
    ]
    residual_cosines = pairwise_abs_cosines(residual_units) if len(residual_units) >= 2 else []
    residual_cos_mean = statistics.mean(row[2] for row in residual_cosines) if residual_cosines else 0.0

    energy = singular_values * singular_values
    total_energy = float(energy.sum().item())
    singular_energy = (
        [float(v.item() / total_energy) for v in energy[: min(8, int(energy.numel()))]]
        if total_energy > eps
        else []
    )

    residual_norm_values = [float(v.item()) for v in residual_norms]
    return SharedLocalDecompositionResult(
        layer=layer,
        shared_rank=rank,
        n_surfaces=n_surfaces,
        dim=dim,
        shared_energy_fraction=float(shared_fractions.mean().item()),
        local_energy_fraction=float((1.0 - shared_fractions).mean().item()),
        mean_subspace_alignment=float(torch.sqrt(shared_fractions).mean().item()),
        residual_pairwise_abs_cos_mean=float(residual_cos_mean),
        residual_norm_mean=statistics.mean(residual_norm_values),
        residual_norm_sd=statistics.stdev(residual_norm_values) if len(residual_norm_values) > 1 else 0.0,
        singular_value_energy=singular_energy,
    )


def shared_local_decomposition(
    model: Any,
    layer: int,
    prompt_pairs: Sequence[tuple[str, str]],
    *,
    shared_rank: int = 1,
) -> SharedLocalDecompositionResult:
    deltas = collect_residual_deltas(model, [layer], prompt_pairs)
    return shared_local_decomposition_from_deltas(deltas, layer=layer, shared_rank=shared_rank)


def _layer_distribution(rows: Sequence[PatchResult], *, n_layers: int) -> tuple[list[int], list[float]]:
    by_layer = {int(row.layer): float(row.normalized_effect) for row in rows}
    layers = list(range(n_layers))
    weights = positive_score_distribution([by_layer.get(layer, 0.0) for layer in layers])
    return layers, weights


def layer_profile_from_results(
    label: str,
    rows: Sequence[PatchResult],
    *,
    n_layers: int,
) -> LayerProfileResult:
    layers, weights = _layer_distribution(rows, n_layers=n_layers)
    active = [weight for weight in weights if weight > 0.0]
    if not weights or not active:
        return LayerProfileResult(
            label=label,
            n_layers=n_layers,
            active_layers=0,
            peak_layer=-1,
            peak_mass=0.0,
            mean_layer=float("nan"),
            layer_sd=float("nan"),
            entropy=0.0,
            normalized_entropy=0.0,
            effective_layers=0.0,
            top3_mass=0.0,
        )
    peak_ix = max(range(len(weights)), key=lambda ix: weights[ix])
    mean_layer = sum(layer * weight for layer, weight in zip(layers, weights, strict=True))
    layer_sd = math.sqrt(
        sum(((layer - mean_layer) ** 2) * weight for layer, weight in zip(layers, weights, strict=True))
    )
    entropy = -sum(weight * math.log(weight) for weight in weights if weight > 0.0)
    top3_mass = sum(sorted(weights, reverse=True)[:3])
    return LayerProfileResult(
        label=label,
        n_layers=n_layers,
        active_layers=len(active),
        peak_layer=layers[peak_ix],
        peak_mass=weights[peak_ix],
        mean_layer=float(mean_layer),
        layer_sd=float(layer_sd),
        entropy=float(entropy),
        normalized_entropy=normalized_entropy(weights),
        effective_layers=effective_support(weights),
        top3_mass=float(top3_mass),
    )


def layer_profile_distance(
    left_label: str,
    left_rows: Sequence[PatchResult],
    right_label: str,
    right_rows: Sequence[PatchResult],
    *,
    n_layers: int,
) -> LayerProfileDistance:
    _, left = _layer_distribution(left_rows, n_layers=n_layers)
    _, right = _layer_distribution(right_rows, n_layers=n_layers)
    if not any(weight > 0.0 for weight in left) or not any(weight > 0.0 for weight in right):
        return LayerProfileDistance(
            left_label=left_label,
            right_label=right_label,
            symmetric_kl=float("nan"),
            earth_mover=float("nan"),
        )
    return LayerProfileDistance(
        left_label=left_label,
        right_label=right_label,
        symmetric_kl=0.5 * (kl_divergence(left, right) + kl_divergence(right, left)),
        earth_mover=earth_mover_distance_1d(left, right),
    )


def default_layer_bands(focal_layer: int, n_layers: int, *, half_width: int = 2) -> list[tuple[str, list[int]]]:
    focal = max(0, min(int(focal_layer), int(n_layers) - 1))
    bands: list[tuple[str, list[int]]] = []

    def add(label: str, layers: Sequence[int]) -> None:
        clean_layers = sorted({int(layer) for layer in layers if 0 <= int(layer) < int(n_layers)})
        if clean_layers and (label, clean_layers) not in bands:
            bands.append((label, clean_layers))

    add(f"L{focal}", [focal])
    add(f"L{max(0, focal - 1)}-L{focal}", range(max(0, focal - 1), focal + 1))
    add(f"L{max(0, focal - 2)}-L{focal}", range(max(0, focal - 2), focal + 1))
    add(
        f"L{max(0, focal - half_width)}-L{min(n_layers - 1, focal + half_width)}",
        range(max(0, focal - half_width), min(n_layers - 1, focal + half_width) + 1),
    )
    return bands


def summarize_layer_profile(label: str, rows: Sequence[PatchResult], *, n_layers: int) -> LayerProfileResult:
    return layer_profile_from_results(label, rows, n_layers=n_layers)


def layer_band_reroute(
    model: Any,
    corrupt_prompt: str,
    clean_cache: Any,
    baseline: BaselineMetrics,
    *,
    target_token: str,
    distractor_token: str,
    bands: Sequence[tuple[str, Sequence[int]]],
) -> tuple[list[LayerBandRerouteResult], list[PatchResult]]:
    summary_rows: list[LayerBandRerouteResult] = []
    patch_rows: list[PatchResult] = []
    target_token_id = model.to_single_token(target_token)
    distractor_token_id = model.to_single_token(distractor_token)
    n_layers = int(model.cfg.n_layers)
    competitive_layers = max(0, n_layers - 1)

    for label, raw_layers in bands:
        ablated = sorted({int(layer) for layer in raw_layers if 0 <= int(layer) < n_layers})
        base_hooks = [(f"blocks.{layer}.hook_resid_post", zero_last_pos()) for layer in ablated]
        ablated_logits = model.run_with_hooks(corrupt_prompt, fwd_hooks=base_hooks)
        ablated_tgt, _dist, ablated_margin, _nt, _nm = patch_metrics(
            model,
            ablated_logits,
            target_token_id,
            distractor_token_id,
            baseline,
            direction="denoise",
        )
        rows: list[PatchResult] = []
        for layer in range(n_layers):
            if layer in ablated:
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
            rows.append(
                PatchResult(
                    site="hook_resid_post_den_band_reroute",
                    layer=layer,
                    target_logit=tgt,
                    distractor_logit=dist,
                    logit_margin=margin,
                    normalized_effect=nt,
                    normalized_margin_effect=nm,
                    prompt_label=label,
                    direction="denoise",
                )
            )
        patch_rows.extend(rows)
        competitive = [row for row in rows if row.layer < competitive_layers]
        best = top_k_scores(competitive or rows, 1)[0] if rows else None
        profile = summarize_layer_profile(label, competitive, n_layers=competitive_layers) if competitive_layers > 0 else None
        summary_rows.append(
            LayerBandRerouteResult(
                band_label=label,
                ablated_layers=",".join(str(layer) for layer in ablated),
                ablated_count=len(ablated),
                best_layer=best.layer if best else -1,
                best_nt=best.normalized_effect if best else float("nan"),
                best_nm=best.normalized_margin_effect if best else float("nan"),
                profile_entropy=profile.normalized_entropy if profile else float("nan"),
                profile_effective_layers=profile.effective_layers if profile else float("nan"),
                profile_top3_mass=profile.top3_mass if profile else float("nan"),
                ablated_target_logit=ablated_tgt,
                ablated_margin=ablated_margin,
            )
        )
    return summary_rows, patch_rows


def _layer_rescue_hook(
    clean_cache: Any,
    *,
    hook_name: str,
    mode: str,
    q_rows_by_layer: dict[int, torch.Tensor],
    layer: int,
):
    if mode == "full":
        return last_pos_full_patch(clean_cache)
    if mode == "subspace":
        return make_subspace_residual_hook(clean_cache, q_rows_by_layer[layer])
    raise ValueError(f"unknown rescue mode {mode!r}")


def layer_band_ablate_and_rescue(
    model: Any,
    corrupt_prompt: str,
    clean_cache: Any,
    baseline: BaselineMetrics,
    *,
    target_token: str,
    distractor_token: str,
    bands: Sequence[tuple[str, Sequence[int]]],
    prompt_pairs_for_contrast: Sequence[tuple[str, str]],
    rank: int = 8,
    surface_id: str = "",
    surface_domain: str = "",
    focal_layer: int = -1,
) -> list[LayerBandRescueResult]:
    """Zero each layer band, then rescue with single-layer or joint clean/subspace patches.

    This is a stricter follow-up to layer-band reroute sweeps: instead of asking
    where the best remaining patch moves after an ablation, it asks whether a
    specific candidate layer can substitute for the removed band.
    """

    rows: list[LayerBandRescueResult] = []
    target_token_id = model.to_single_token(target_token)
    distractor_token_id = model.to_single_token(distractor_token)
    n_layers = int(model.cfg.n_layers)
    clean_bands: list[tuple[str, list[int]]] = []
    candidate_layers: set[int] = set()
    for label, raw_layers in bands:
        layers = sorted({int(layer) for layer in raw_layers if 0 <= int(layer) < n_layers})
        if not layers:
            continue
        clean_bands.append((label, layers))
        candidate_layers.update(layers)

    q_rows_by_layer: dict[int, torch.Tensor] = {}
    for layer in sorted(candidate_layers):
        deltas = collect_residual_deltas(model, [layer], prompt_pairs_for_contrast)
        actual_rank = max(1, min(int(rank), len(deltas), int(model.cfg.d_model)))
        q_rows_by_layer[layer] = contrast_basis_rows(deltas, rank=actual_rank)

    def score(
        *,
        band_label: str,
        ablated: Sequence[int],
        rescue_label: str,
        rescue_layers: Sequence[int],
        rescue_mode: str,
    ) -> None:
        rescue_set = {int(layer) for layer in rescue_layers}
        hooks = []
        for layer in ablated:
            hook_name = f"blocks.{layer}.hook_resid_post"
            if layer in rescue_set:
                hooks.append(
                    (
                        hook_name,
                        _layer_rescue_hook(
                            clean_cache,
                            hook_name=hook_name,
                            mode=rescue_mode,
                            q_rows_by_layer=q_rows_by_layer,
                            layer=layer,
                        ),
                    )
                )
            else:
                hooks.append((hook_name, zero_last_pos()))
        logits = model.run_with_hooks(corrupt_prompt, fwd_hooks=hooks)
        tgt, dist, margin, nt, nm = patch_metrics(
            model,
            logits,
            target_token_id,
            distractor_token_id,
            baseline,
            direction="denoise",
        )
        if rescue_mode == "subspace" and rescue_set:
            actual_rank = min(int(q_rows_by_layer[layer].shape[0]) for layer in rescue_set)
        else:
            actual_rank = 0
        rows.append(
            LayerBandRescueResult(
                band_label=band_label,
                ablated_layers=",".join(str(layer) for layer in ablated),
                ablated_count=len(ablated),
                rescue_label=rescue_label,
                rescue_layers=",".join(str(layer) for layer in sorted(rescue_set)),
                rescue_mode=rescue_mode,
                rank=actual_rank,
                target_logit=tgt,
                distractor_logit=dist,
                logit_margin=margin,
                nt=nt,
                nm=nm,
                surface_id=surface_id,
                surface_domain=surface_domain,
                focal_layer=focal_layer,
            )
        )

    for band_label, ablated in clean_bands:
        score(
            band_label=band_label,
            ablated=ablated,
            rescue_label="none",
            rescue_layers=[],
            rescue_mode="none",
        )
        for layer in ablated:
            score(
                band_label=band_label,
                ablated=ablated,
                rescue_label=f"L{layer}",
                rescue_layers=[layer],
                rescue_mode="full",
            )
            score(
                band_label=band_label,
                ablated=ablated,
                rescue_label=f"L{layer}",
                rescue_layers=[layer],
                rescue_mode="subspace",
            )
        score(
            band_label=band_label,
            ablated=ablated,
            rescue_label="joint band",
            rescue_layers=ablated,
            rescue_mode="full",
        )
        score(
            band_label=band_label,
            ablated=ablated,
            rescue_label="joint band",
            rescue_layers=ablated,
            rescue_mode="subspace",
        )

    return rows


def make_subspace_residual_hook(clean_cache: Any, q_rows_cpu: torch.Tensor):
    def _hook(act: torch.Tensor, hook) -> torch.Tensor:
        clean = clean_cache[hook.name][:, -1, :].detach().to(device=act.device)
        run = act[:, -1, :].detach()
        delta = (clean.float() - run.float()).reshape(-1, 1)
        q = q_rows_cpu.to(device=run.device, dtype=torch.float32)
        coeffs = q @ delta
        recon = (q.T @ coeffs).reshape_as(run.float())
        out = act.clone()
        out[:, -1, :] = run + recon.to(run.dtype)
        return out

    return _hook


def subspace_patch(
    model: Any,
    corrupt_prompt: str,
    clean_cache: Any,
    baseline: BaselineMetrics,
    *,
    target_token: str,
    distractor_token: str,
    focal_layer: int,
    prompt_pairs_for_contrast: Sequence[tuple[str, str]],
    holdout_pairs: int = 0,
    random_trials: int = 3,
    random_seed: int = 0,
) -> SubspacePatchResult:
    pairs_all = list(prompt_pairs_for_contrast)
    if holdout_pairs > 0 and len(pairs_all) > holdout_pairs:
        pairs_fit = pairs_all[: len(pairs_all) - holdout_pairs]
    else:
        pairs_fit = pairs_all

    delta_vecs = collect_residual_deltas(model, [focal_layer], pairs_fit)
    rank = max(2, min(8, len(delta_vecs)))
    q_rows = contrast_basis_rows(delta_vecs, rank=rank)
    hook_name = f"blocks.{focal_layer}.hook_resid_post"

    target_token_id = model.to_single_token(target_token)
    distractor_token_id = model.to_single_token(distractor_token)

    logits_sub = model.run_with_hooks(corrupt_prompt, fwd_hooks=[(hook_name, make_subspace_residual_hook(clean_cache, q_rows))])
    _, _, _, nt_s, nm_s = patch_metrics(
        model,
        logits_sub,
        target_token_id,
        distractor_token_id,
        baseline,
        direction="denoise",
    )

    logits_full = model.run_with_hooks(corrupt_prompt, fwd_hooks=[(hook_name, last_pos_full_patch(clean_cache))])
    _, _, _, nt_f, nm_f = patch_metrics(
        model,
        logits_full,
        target_token_id,
        distractor_token_id,
        baseline,
        direction="denoise",
    )

    r_nt: list[float] = []
    r_nm: list[float] = []
    for i in range(max(0, random_trials)):
        gen = torch.Generator()
        gen.manual_seed(random_seed + i)
        random_q = random_row_orthonormal_basis(dim=int(model.cfg.d_model), rank=rank, generator=gen)
        logits_random = model.run_with_hooks(corrupt_prompt, fwd_hooks=[(hook_name, make_subspace_residual_hook(clean_cache, random_q))])
        _, _, _, nt_r, nm_r = patch_metrics(
            model,
            logits_random,
            target_token_id,
            distractor_token_id,
            baseline,
            direction="denoise",
        )
        if not math.isnan(nt_r):
            r_nt.append(nt_r)
        if not math.isnan(nm_r):
            r_nm.append(nm_r)

    return SubspacePatchResult(
        layer=focal_layer,
        rank=rank,
        full_nt=nt_f,
        full_nm=nm_f,
        subspace_nt=nt_s,
        subspace_nm=nm_s,
        random_nt_mean=statistics.mean(r_nt) if r_nt else None,
        random_nt_sd=statistics.stdev(r_nt) if len(r_nt) > 1 else (0.0 if r_nt else None),
        random_nm_mean=statistics.mean(r_nm) if r_nm else None,
        random_nm_sd=statistics.stdev(r_nm) if len(r_nm) > 1 else (0.0 if r_nm else None),
    )


def rank_scaling_curve(
    model: Any,
    corrupt_prompt: str,
    clean_cache: Any,
    baseline: BaselineMetrics,
    *,
    target_token: str,
    distractor_token: str,
    focal_layer: int,
    prompt_pairs_for_contrast: Sequence[tuple[str, str]],
    ranks: Sequence[int],
    holdout_pairs: int = 0,
    random_trials: int = 3,
    random_seed: int = 0,
) -> list[RankScalingResult]:
    pairs_all = list(prompt_pairs_for_contrast)
    if holdout_pairs > 0 and len(pairs_all) > holdout_pairs:
        pairs_fit = pairs_all[: len(pairs_all) - holdout_pairs]
    else:
        pairs_fit = pairs_all
    delta_vecs = collect_residual_deltas(model, [focal_layer], pairs_fit)
    if not delta_vecs:
        return []
    x = torch.stack([v.reshape(-1).float() for v in delta_vecs], dim=1)
    u, singular_values, _ = torch.linalg.svd(x, full_matrices=False)
    rank_cap = max(1, min(int(u.shape[0]), int(u.shape[1])))
    cumulative_energy, spectral_rank, participation = singular_rank_metrics(singular_values)
    hook_name = f"blocks.{focal_layer}.hook_resid_post"
    target_token_id = model.to_single_token(target_token)
    distractor_token_id = model.to_single_token(distractor_token)

    def eval_q(candidate_q_rows: torch.Tensor) -> tuple[float, float]:
        logits = model.run_with_hooks(
            corrupt_prompt,
            fwd_hooks=[(hook_name, make_subspace_residual_hook(clean_cache, candidate_q_rows))],
        )
        _, _, _, nt, nm = patch_metrics(
            model,
            logits,
            target_token_id,
            distractor_token_id,
            baseline,
            direction="denoise",
        )
        return nt, nm

    logits_full = model.run_with_hooks(corrupt_prompt, fwd_hooks=[(hook_name, last_pos_full_patch(clean_cache))])
    _, _, _, nt_f, nm_f = patch_metrics(
        model,
        logits_full,
        target_token_id,
        distractor_token_id,
        baseline,
        direction="denoise",
    )

    rows: list[RankScalingResult] = []
    seen: set[int] = set()
    for requested in ranks:
        rr = max(1, min(int(requested), rank_cap))
        if rr in seen:
            continue
        seen.add(rr)
        q_rows = u[:, :rr].T.contiguous().detach().cpu()
        nt_s, nm_s = eval_q(q_rows)
        r_nt: list[float] = []
        r_nm: list[float] = []
        for i in range(max(0, random_trials)):
            gen = torch.Generator()
            gen.manual_seed(random_seed + 1009 * rr + i)
            random_q = random_row_orthonormal_basis(dim=int(q_rows.shape[1]), rank=rr, generator=gen)
            nt_r, nm_r = eval_q(random_q)
            r_nt.append(nt_r)
            r_nm.append(nm_r)
        nt_mean, nt_sd = finite_mean_sd(r_nt)
        nm_mean, nm_sd = finite_mean_sd(r_nm)
        rows.append(
            RankScalingResult(
                layer=focal_layer,
                requested_rank=int(requested),
                rank=rr,
                n_fit=len(delta_vecs),
                full_nt=nt_f,
                full_nm=nm_f,
                subspace_nt=nt_s,
                subspace_nm=nm_s,
                random_nt_mean=nt_mean,
                random_nt_sd=nt_sd,
                random_nm_mean=nm_mean,
                random_nm_sd=nm_sd,
                cumulative_energy=cumulative_energy[rr - 1] if rr - 1 < len(cumulative_energy) else float("nan"),
                spectral_effective_rank=spectral_rank,
                participation_rank=participation,
            )
        )
    return rows


def evaluate_basis_transfer(
    model: Any,
    *,
    clean_prompt: str,
    corrupt_prompt: str,
    target_token: str,
    distractor_token: str,
    focal_layer: int,
    q_rows: torch.Tensor,
    random_trials: int,
    random_seed: int,
    empirical_q_rows: Sequence[torch.Tensor] = (),
) -> tuple[BaselineMetrics, SubspacePatchResult]:
    clean_logits, clean_cache = model.run_with_cache(clean_prompt)
    corrupt_logits, _ = model.run_with_cache(corrupt_prompt)
    baseline = baseline_for_logits(model, clean_logits, corrupt_logits, target_token, distractor_token)
    hook_name = f"blocks.{focal_layer}.hook_resid_post"
    rank = int(q_rows.shape[0])
    target_token_id = model.to_single_token(target_token)
    distractor_token_id = model.to_single_token(distractor_token)

    def eval_q(candidate_q_rows: torch.Tensor) -> tuple[float, float]:
        logits = model.run_with_hooks(
            corrupt_prompt,
            fwd_hooks=[(hook_name, make_subspace_residual_hook(clean_cache, candidate_q_rows))],
        )
        _, _, _, nt, nm = patch_metrics(
            model,
            logits,
            target_token_id,
            distractor_token_id,
            baseline,
            direction="denoise",
        )
        return nt, nm

    nt_s, nm_s = eval_q(q_rows)
    logits_full = model.run_with_hooks(corrupt_prompt, fwd_hooks=[(hook_name, last_pos_full_patch(clean_cache))])
    _, _, _, nt_f, nm_f = patch_metrics(
        model,
        logits_full,
        target_token_id,
        distractor_token_id,
        baseline,
        direction="denoise",
    )

    r_nt: list[float] = []
    r_nm: list[float] = []
    for i in range(max(0, random_trials)):
        gen = torch.Generator()
        gen.manual_seed(random_seed + i)
        random_q = random_row_orthonormal_basis(dim=int(model.cfg.d_model), rank=rank, generator=gen)
        nt_r, nm_r = eval_q(random_q)
        r_nt.append(nt_r)
        r_nm.append(nm_r)
    nt_mean, nt_sd = finite_mean_sd(r_nt)
    nm_mean, nm_sd = finite_mean_sd(r_nm)

    empirical_nt: list[float] = []
    empirical_nm: list[float] = []
    for empirical_q in empirical_q_rows:
        nt_e, nm_e = eval_q(empirical_q)
        empirical_nt.append(nt_e)
        empirical_nm.append(nm_e)
    empirical_nt_mean, empirical_nt_sd = finite_mean_sd(empirical_nt)
    empirical_nm_mean, empirical_nm_sd = finite_mean_sd(empirical_nm)

    return baseline, SubspacePatchResult(
        layer=focal_layer,
        rank=rank,
        full_nt=nt_f,
        full_nm=nm_f,
        subspace_nt=nt_s,
        subspace_nm=nm_s,
        random_nt_mean=nt_mean,
        random_nt_sd=nt_sd,
        random_nm_mean=nm_mean,
        random_nm_sd=nm_sd,
        empirical_nt_mean=empirical_nt_mean,
        empirical_nt_sd=empirical_nt_sd,
        empirical_nm_mean=empirical_nm_mean,
        empirical_nm_sd=empirical_nm_sd,
    )


def cross_domain_subspace_transfer(
    model: Any,
    *,
    specs: Sequence[Any],
    fit_domains: Sequence[str],
    fit_domain_groups: Sequence[Sequence[str]] | None = None,
    focal_layer: int,
    rank: int,
    min_abs_target_gap: float,
    include_fit_domain_tests: bool = False,
    random_trials: int = 3,
    random_seed: int = 0,
    empirical_null_trials: int = 0,
    empirical_null_seed: int = 0,
) -> list[CrossDomainTransferResult]:
    by_domain: dict[str, list[Any]] = {}
    for spec in specs:
        by_domain.setdefault(str(spec.domain), []).append(spec)
    delta_cache: dict[str, torch.Tensor] = {}

    def spec_key(spec: Any) -> str:
        return f"{getattr(spec, 'id', id(spec))}:{spec.clean_prompt}:{spec.corrupt_prompt}"

    def delta_for_spec(spec: Any) -> torch.Tensor:
        key = spec_key(spec)
        if key not in delta_cache:
            delta_cache[key] = collect_residual_deltas(
                model,
                [focal_layer],
                [(spec.clean_prompt, spec.corrupt_prompt)],
            )[0]
        return delta_cache[key]

    def empirical_null_bases(
        *,
        active_fit_domains: set[str],
        test_domain: str,
        n_fit: int,
        fit_rank: int,
        trial_seed: int,
    ) -> list[torch.Tensor]:
        if empirical_null_trials <= 0:
            return []
        pool = [
            spec
            for spec in specs
            if str(spec.domain) not in active_fit_domains and str(spec.domain) != test_domain
        ]
        sample_size = min(max(1, int(n_fit)), len(pool))
        if sample_size < fit_rank:
            return []
        rng = random.Random(trial_seed)
        bases: list[torch.Tensor] = []
        for _ in range(empirical_null_trials):
            sampled = rng.sample(pool, sample_size)
            bases.append(contrast_basis_rows([delta_for_spec(spec) for spec in sampled], rank=fit_rank))
        return bases

    rows: list[CrossDomainTransferResult] = []
    for fit_domain, fit_domain_list in normalize_cross_domain_fit_groups(fit_domains, fit_domain_groups):
        fit_specs = [spec for domain in fit_domain_list for spec in by_domain.get(domain, [])]
        if not fit_specs:
            continue
        active_fit_domains = sorted({str(spec.domain) for spec in fit_specs})
        active_fit_domain_set = set(active_fit_domains)
        active_fit_domain_string = ",".join(active_fit_domains)
        delta_vecs = [delta_for_spec(spec) for spec in fit_specs]
        fit_rank = max(1, min(int(rank), len(delta_vecs), int(model.cfg.d_model)))
        q_rows = contrast_basis_rows(delta_vecs, rank=fit_rank)
        for test_index, test_spec in enumerate(specs):
            if not include_fit_domain_tests and str(test_spec.domain) in active_fit_domains:
                continue
            try:
                empirical_q_rows = empirical_null_bases(
                    active_fit_domains=active_fit_domain_set,
                    test_domain=str(test_spec.domain),
                    n_fit=len(fit_specs),
                    fit_rank=fit_rank,
                    trial_seed=empirical_null_seed + test_index,
                )
                baseline, result = evaluate_basis_transfer(
                    model,
                    clean_prompt=test_spec.clean_prompt,
                    corrupt_prompt=test_spec.corrupt_prompt,
                    target_token=test_spec.target_token,
                    distractor_token=test_spec.distractor_token,
                    focal_layer=focal_layer,
                    q_rows=q_rows,
                    random_trials=random_trials,
                    random_seed=random_seed,
                    empirical_q_rows=empirical_q_rows,
                )
            except Exception as exc:
                rows.append(
                    CrossDomainTransferResult(
                        fit_domain=fit_domain,
                        test_id=str(test_spec.id),
                        test_domain=str(test_spec.domain),
                        layer=focal_layer,
                        rank=fit_rank,
                        n_fit=len(fit_specs),
                        full_nt=float("nan"),
                        full_nm=float("nan"),
                        subspace_nt=float("nan"),
                        subspace_nm=float("nan"),
                        transfer_nt=float("nan"),
                        transfer_nm=float("nan"),
                        random_nt_mean=None,
                        random_nt_sd=None,
                        random_nm_mean=None,
                        random_nm_sd=None,
                        empirical_nt_mean=None,
                        empirical_nt_sd=None,
                        empirical_nm_mean=None,
                        empirical_nm_sd=None,
                        clean_target_gap=float("nan"),
                        clean_margin_gap=float("nan"),
                        fit_domains=active_fit_domain_string,
                        n_fit_domains=len(active_fit_domains),
                        skipped_reason=type(exc).__name__,
                    )
                )
                continue
            skip = ""
            if baseline.target_gap <= 0.0:
                skip = "inverted_target_gap"
            elif abs(baseline.target_gap) < min_abs_target_gap:
                skip = "thin_target_gap"
            rows.append(
                CrossDomainTransferResult(
                    fit_domain=fit_domain,
                    test_id=str(test_spec.id),
                    test_domain=str(test_spec.domain),
                    layer=focal_layer,
                    rank=fit_rank,
                    n_fit=len(fit_specs),
                    full_nt=result.full_nt,
                    full_nm=result.full_nm,
                    subspace_nt=result.subspace_nt,
                    subspace_nm=result.subspace_nm,
                    transfer_nt=result.transfer_nt,
                    transfer_nm=result.transfer_nm,
                    random_nt_mean=result.random_nt_mean,
                    random_nt_sd=result.random_nt_sd,
                    random_nm_mean=result.random_nm_mean,
                    random_nm_sd=result.random_nm_sd,
                    empirical_nt_mean=result.empirical_nt_mean,
                    empirical_nt_sd=result.empirical_nt_sd,
                    empirical_nm_mean=result.empirical_nm_mean,
                    empirical_nm_sd=result.empirical_nm_sd,
                    clean_target_gap=baseline.target_gap,
                    clean_margin_gap=baseline.margin_gap,
                    fit_domains=active_fit_domain_string,
                    n_fit_domains=len(active_fit_domains),
                    skipped_reason=skip,
                )
            )
    return rows


def cross_domain_transfer_summary(rows: Sequence[CrossDomainTransferResult]) -> list[CrossDomainAggregateResult]:
    grouped: dict[tuple[str, str], list[CrossDomainTransferResult]] = {}
    for row in rows:
        grouped.setdefault((row.fit_domain, row.test_domain), []).append(row)
    out: list[CrossDomainAggregateResult] = []
    for (fit_domain, test_domain), group in sorted(grouped.items()):
        eligible = [row for row in group if not row.skipped_reason]
        first = eligible[0] if eligible else group[0]
        out.append(
            CrossDomainAggregateResult(
                fit_domain=fit_domain,
                fit_domains=first.fit_domains,
                test_domain=test_domain,
                n_total=len(group),
                n_eligible=len(eligible),
                n_skipped=len(group) - len(eligible),
                n_fit=first.n_fit,
                n_fit_domains=first.n_fit_domains,
                rank=first.rank,
                mean_clean_target_gap=finite_mean([row.clean_target_gap for row in eligible]),
                mean_transfer_nt=finite_mean([row.transfer_nt for row in eligible]),
                mean_transfer_nm=finite_mean([row.transfer_nm for row in eligible]),
                mean_subspace_nt=finite_mean([row.subspace_nt for row in eligible]),
                mean_random_nt=finite_mean([row.random_nt_mean for row in eligible]),
                mean_random_nt_gap=finite_mean([row.random_nt_gap for row in eligible]),
                mean_random_nt_z=finite_mean([row.random_nt_z for row in eligible]),
                mean_empirical_nt=finite_mean([row.empirical_nt_mean for row in eligible]),
                mean_empirical_nt_gap=finite_mean([row.empirical_nt_gap for row in eligible]),
                mean_empirical_nt_z=finite_mean([row.empirical_nt_z for row in eligible]),
                mean_full_nt=finite_mean([row.full_nt for row in eligible]),
                mean_full_nm=finite_mean([row.full_nm for row in eligible]),
            )
        )
    return out


class TinySparseAE(nn.Module):
    def __init__(self, dim: int, latent_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Linear(dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, dim)

    def encode_latent_nonneg(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.encoder(x))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode_latent_nonneg(x)
        return self.decoder(z), z


def train_tiny_sae(model_ae: TinySparseAE, x: torch.Tensor, *, steps: int, lr: float, l1: float) -> None:
    opt = torch.optim.Adam(model_ae.parameters(), lr=lr)
    for _ in range(max(0, int(steps))):
        opt.zero_grad()
        x_hat, z = model_ae(x.float())
        rec_loss = nn.functional.mse_loss(x_hat, x.float())
        sparse_loss = z.abs().mean() * l1
        (rec_loss + sparse_loss).backward()
        opt.step()


def make_latent_transfer_hook(clean_cache: Any, corrupt_cache: Any, ae: TinySparseAE, *, k_latents: int):
    def _hook(act: torch.Tensor, hook) -> torch.Tensor:
        corr_ref = corrupt_cache[hook.name][:, -1, :].detach().float().to(next(ae.parameters()).device)
        clean = clean_cache[hook.name][:, -1, :].detach().float().to(next(ae.parameters()).device)
        run = act[:, -1, :].detach().float().to(next(ae.parameters()).device)
        z_run = ae.encode_latent_nonneg(run)
        z_clean = ae.encode_latent_nonneg(clean)
        z_corrupt = ae.encode_latent_nonneg(corr_ref)
        focus = torch.abs(z_clean - z_corrupt)
        kk = max(1, min(k_latents, int(focus.numel())))
        _, ix = torch.topk(focus.reshape(-1), kk)
        z_patch = z_run.clone().reshape(-1)
        z_patch[ix] = z_clean.reshape(-1)[ix]
        recon = ae.decoder(z_patch.reshape_as(z_run))
        out = act.clone()
        out[:, -1, :] = recon.to(device=act.device, dtype=act.dtype)
        return out

    return _hook


def tiny_sae_latent_transfer(
    model: Any,
    corrupt_prompt: str,
    clean_cache: Any,
    corrupt_cache: Any,
    baseline: BaselineMetrics,
    *,
    target_token: str,
    distractor_token: str,
    focal_layer: int,
    prompt_pairs_for_training: Sequence[tuple[str, str]],
    steps: int,
    l1: float,
    topk: int,
) -> LatentTransferResult:
    hook_name = f"blocks.{focal_layer}.hook_resid_post"
    samples: list[torch.Tensor] = []
    for clean_prompt, corrupt_prompt_train in prompt_pairs_for_training[: min(8, len(prompt_pairs_for_training))]:
        _, clean_train_cache = model.run_with_cache(clean_prompt)
        _, corrupt_train_cache = model.run_with_cache(corrupt_prompt_train)
        samples.append(clean_train_cache[hook_name][:, -1, :].reshape(-1).detach().cpu().float())
        samples.append(corrupt_train_cache[hook_name][:, -1, :].reshape(-1).detach().cpu().float())
    if not samples:
        raise ValueError("need at least one prompt pair for toy SAE training")
    device = next(model.parameters()).device
    x = torch.stack(samples, dim=0).float().to(device)
    latent_dim = min(512, max(96, int(model.cfg.d_model)))
    ae = TinySparseAE(int(model.cfg.d_model), latent_dim).to(device)
    train_tiny_sae(ae, x, steps=steps, lr=2e-3, l1=l1)
    target_token_id = model.to_single_token(target_token)
    distractor_token_id = model.to_single_token(distractor_token)
    logits = model.run_with_hooks(
        corrupt_prompt,
        fwd_hooks=[(hook_name, make_latent_transfer_hook(clean_cache, corrupt_cache, ae, k_latents=topk))],
    )
    _, _, _, nt, nm = patch_metrics(
        model,
        logits,
        target_token_id,
        distractor_token_id,
        baseline,
        direction="denoise",
    )
    return LatentTransferResult(layer=focal_layer, latent_dim=latent_dim, steps=steps, topk=topk, nt=nt, nm=nm)


def ranked_competitive_residual(
    model: Any,
    corrupt_prompt: str,
    clean_cache: Any,
    baseline: BaselineMetrics,
    *,
    target_token: str,
    distractor_token: str,
    exclude_layers: set[int],
) -> list[tuple[int, float, float]]:
    rows: list[tuple[int, float, float]] = []
    target_token_id = model.to_single_token(target_token)
    distractor_token_id = model.to_single_token(distractor_token)
    for layer in range(int(model.cfg.n_layers)):
        if layer in exclude_layers:
            continue
        hook_name = f"blocks.{layer}.hook_resid_post"
        logits = model.run_with_hooks(corrupt_prompt, fwd_hooks=[(hook_name, last_pos_full_patch(clean_cache))])
        _, _, _, nt, nm = patch_metrics(
            model,
            logits,
            target_token_id,
            distractor_token_id,
            baseline,
            direction="denoise",
        )
        score = nt if not math.isnan(nt) else float("-inf")
        rows.append((layer, float(score), float(nm) if not math.isnan(nm) else float("nan")))
    rows.sort(key=lambda row: row[1], reverse=True)
    return rows


def fingerprint_attack(
    model: Any,
    corrupt_prompt: str,
    clean_cache: Any,
    baseline: BaselineMetrics,
    *,
    target_token: str,
    distractor_token: str,
    exclude_layers: set[int],
    trials: int,
    seed: int,
) -> FingerprintAttackResult:
    ranked = ranked_competitive_residual(
        model,
        corrupt_prompt,
        clean_cache,
        baseline,
        target_token=target_token,
        distractor_token=distractor_token,
        exclude_layers=exclude_layers,
    )
    base_layer = ranked[0][0] if ranked else -1
    rng = random.Random(seed)
    mutations = (
        lambda t: t.replace("The capital", "The principal city acting as capital"),
        lambda t: t.replace("France", "the nation France"),
        lambda t: t.replace(". The correct answer is", "! The correct answer is"),
        lambda t: re.sub(r"\s+", "  ", t, count=1),
        lambda t: t.lower(),
        lambda t: t.replace("capital of France", "French capital seat"),
        lambda t: t.replace("is Rome.", "is Rome geographically listed incorrectly among wrong choices as."),
    )

    best_drift = -1
    best_prompt = corrupt_prompt
    best_layer = base_layer
    best_target = baseline.corrupt_tgt
    best_margin = baseline.corrupt_margin
    best_nt = float("nan")
    best_nm = float("nan")

    for _ in range(max(0, trials)):
        candidate = rng.choice(mutations)(corrupt_prompt)
        if candidate == corrupt_prompt:
            continue
        logits_candidate, _ = model.run_with_cache(candidate)
        rt = token_logit(model, logits_candidate, target_token)
        rd = token_logit(model, logits_candidate, distractor_token)
        mutant_margin = rt - rd
        if rt >= baseline.clean_tgt - 1e-9 or abs(baseline.clean_tgt - rt) < 0.85:
            continue
        mutant_baseline = BaselineMetrics(
            clean_tgt=baseline.clean_tgt,
            corrupt_tgt=rt,
            clean_dist=baseline.clean_dist,
            corrupt_dist=rd,
            clean_margin=baseline.clean_margin,
            corrupt_margin=mutant_margin,
        )
        ranked_mut = ranked_competitive_residual(
            model,
            candidate,
            clean_cache,
            mutant_baseline,
            target_token=target_token,
            distractor_token=distractor_token,
            exclude_layers=exclude_layers,
        )
        if not ranked_mut:
            continue
        layer = ranked_mut[0][0]
        drift = abs(layer - base_layer)
        if drift > best_drift:
            hook_name = f"blocks.{layer}.hook_resid_post"
            patched = model.run_with_hooks(candidate, fwd_hooks=[(hook_name, last_pos_full_patch(clean_cache))])
            target_token_id = model.to_single_token(target_token)
            distractor_token_id = model.to_single_token(distractor_token)
            _, _, _, nt, nm = patch_metrics(
                model,
                patched,
                target_token_id,
                distractor_token_id,
                mutant_baseline,
                direction="denoise",
            )
            best_drift = drift
            best_prompt = candidate
            best_layer = layer
            best_target = rt
            best_margin = mutant_margin
            best_nt = nt
            best_nm = nm

    return FingerprintAttackResult(
        baseline_layer=base_layer,
        shifted_layer=best_layer,
        drift=max(0, best_drift),
        mutated_corrupt_prompt=best_prompt,
        mutant_target_logit=best_target,
        mutant_margin=best_margin,
        shifted_patch_nt=best_nt,
        shifted_patch_nm=best_nm,
    )
