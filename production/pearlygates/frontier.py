"""Frontier-style probes: contrast subspaces, toy SAE transfer, fingerprint drift."""

from __future__ import annotations

import math
import random
import re
import statistics
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn

from .hooks import last_pos_full_patch
from .metrics import BaselineMetrics
from .patching import patch_metrics, token_logit


@dataclass(frozen=True)
class SubspacePatchResult:
    layer: int
    rank: int
    full_nt: float
    full_nm: float
    subspace_nt: float
    subspace_nm: float
    random_nt_mean: float | None = None
    random_nt_sd: float | None = None
    random_nm_mean: float | None = None
    random_nm_sd: float | None = None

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

    logits_sub = model.run_with_hooks(corrupt_prompt, fwd_hooks=[(hook_name, make_subspace_residual_hook(clean_cache, q_rows))])
    _, _, _, nt_s, nm_s = patch_metrics(
        model,
        logits_sub,
        target_token,
        distractor_token,
        baseline,
        direction="denoise",
    )

    logits_full = model.run_with_hooks(corrupt_prompt, fwd_hooks=[(hook_name, last_pos_full_patch(clean_cache))])
    _, _, _, nt_f, nm_f = patch_metrics(
        model,
        logits_full,
        target_token,
        distractor_token,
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
            target_token,
            distractor_token,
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
    x = torch.stack(samples, dim=0).float()
    latent_dim = min(512, max(96, int(model.cfg.d_model)))
    ae = TinySparseAE(int(model.cfg.d_model), latent_dim)
    train_tiny_sae(ae, x, steps=steps, lr=2e-3, l1=l1)
    ae = ae.to(next(model.parameters()).device)
    logits = model.run_with_hooks(
        corrupt_prompt,
        fwd_hooks=[(hook_name, make_latent_transfer_hook(clean_cache, corrupt_cache, ae, k_latents=topk))],
    )
    _, _, _, nt, nm = patch_metrics(
        model,
        logits,
        target_token,
        distractor_token,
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
    for layer in range(int(model.cfg.n_layers)):
        if layer in exclude_layers:
            continue
        hook_name = f"blocks.{layer}.hook_resid_post"
        logits = model.run_with_hooks(corrupt_prompt, fwd_hooks=[(hook_name, last_pos_full_patch(clean_cache))])
        _, _, _, nt, nm = patch_metrics(
            model,
            logits,
            target_token,
            distractor_token,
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
            _, _, _, nt, nm = patch_metrics(
                model,
                patched,
                target_token,
                distractor_token,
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
