"""High-level orchestration for PearlyGates experiments."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .config import RunConfig
from .frontier import (
    CrossDomainAggregateResult,
    CrossDomainTransferResult,
    FingerprintAttackResult,
    LatentTransferResult,
    LayerBandRescueResult,
    LayerBandRerouteResult,
    LayerProfileDistance,
    LayerProfileResult,
    RankScalingResult,
    SharedLocalDecompositionResult,
    SubspacePatchResult,
    cross_domain_subspace_transfer,
    cross_domain_transfer_summary,
    default_layer_bands,
    fingerprint_attack,
    layer_band_ablate_and_rescue,
    layer_band_reroute,
    layer_profile_distance,
    layer_profile_from_results,
    pairwise_abs_cosines,
    per_pair_unit_deltas_lastpos,
    rank_scaling_curve,
    ranked_competitive_residual,
    shared_local_decomposition,
    subspace_patch,
    tiny_sae_latent_transfer,
)
from .metrics import BaselineMetrics, BenchmarkOutcome, PatchResult
from .milestone import (
    AttentionPathResult,
    FrozenAttentionResult,
    SaeLensTransferResult,
    attention_path_interventions,
    frozen_attention_patch,
    saelens_topk_transfer,
)
from .patching import (
    benchmark_quick,
    best_residual_competitive,
    best_result,
    explanation_robustness,
    final_residual_layer_idx,
    run_clean_corrupt,
    sweep_attn_z_denoise,
    sweep_mlp_out_denoise,
    sweep_resid_post_denoise,
    sweep_resid_post_noise,
    token_logit,
    top_k_scores,
    validate_single_tokens,
)
from .reporting import write_csv, write_json
from .specs import (
    AUTO_STRESS_PAIRS,
    BENCHMARK_SUITE,
    CANONICAL_FRANCE,
    PROMPT_VARIANTS,
    BenchmarkSpec,
    FalsificationPrompt,
)
from .worldline import (
    WORLDLINE_SUITE,
    audit_worldline_cases,
    compare_worldline_to_model_logits,
    score_worldline_suite,
    worldline_corrupt_candidates,
)


@dataclass
class PrimaryRun:
    baseline: BaselineMetrics
    resid_denoise: list[PatchResult]
    resid_noise: list[PatchResult]
    mlp_denoise: list[PatchResult] = field(default_factory=list)
    head_z_denoise: list[PatchResult] = field(default_factory=list)
    best_resid_denoise: PatchResult | None = None
    best_resid_noise: PatchResult | None = None
    best_mlp: PatchResult | None = None
    best_head: PatchResult | None = None
    joint_top2_resid: PatchResult | None = None
    benchmark_id: str = ""
    domain: str = ""


@dataclass
class PearlyGatesRun:
    config: dict[str, Any]
    primary_spec_id: str = ""
    primary_calibrated: bool = False
    skipped_specs: list[dict[str, Any]] = field(default_factory=list)
    benchmark_outcomes: list[BenchmarkOutcome] = field(default_factory=list)
    worldline_outcomes: list[BenchmarkOutcome] = field(default_factory=list)
    worldline_skipped_specs: list[dict[str, Any]] = field(default_factory=list)
    worldline_surface_rows: list[dict[str, Any]] = field(default_factory=list)
    worldline_preference_rows: list[dict[str, Any]] = field(default_factory=list)
    worldline_model_alignment_rows: list[dict[str, Any]] = field(default_factory=list)
    worldline_audit_rows: list[dict[str, Any]] = field(default_factory=list)
    primary: PrimaryRun | None = None
    falsification_rows: dict[str, list[PatchResult]] = field(default_factory=dict)
    robustness: Any | None = None
    stress_rows: dict[str, list[PatchResult]] = field(default_factory=dict)
    frontier_subspace: SubspacePatchResult | None = None
    frontier_subspace_holdout: SubspacePatchResult | None = None
    frontier_rank_scaling: list[RankScalingResult] = field(default_factory=list)
    frontier_shared_local: SharedLocalDecompositionResult | None = None
    frontier_worldline_shared_local: SharedLocalDecompositionResult | None = None
    frontier_layer_profiles: list[LayerProfileResult] = field(default_factory=list)
    frontier_layer_profile_distances: list[LayerProfileDistance] = field(default_factory=list)
    frontier_cross_domain_transfer: list[CrossDomainTransferResult] = field(default_factory=list)
    frontier_cross_domain_summary: list[CrossDomainAggregateResult] = field(default_factory=list)
    frontier_layer_band_reroute: list[LayerBandRerouteResult] = field(default_factory=list)
    frontier_layer_band_reroute_rows: list[PatchResult] = field(default_factory=list)
    frontier_layer_band_rescue: list[LayerBandRescueResult] = field(default_factory=list)
    frontier_pairwise_cosines: list[tuple[int, int, float]] = field(default_factory=list)
    frontier_latent_transfer: LatentTransferResult | None = None
    frontier_ranking: list[tuple[int, float, float]] = field(default_factory=list)
    frontier_attack: FingerprintAttackResult | None = None
    frozen_attention: FrozenAttentionResult | None = None
    attention_path_results: list[AttentionPathResult] = field(default_factory=list)
    saelens_transfer: SaeLensTransferResult | None = None


class PearlyGatesRunner:
    def __init__(self, model: Any, config: RunConfig) -> None:
        self.model = model
        self.config = config
        self.config.apply_env()
        self.output_dir = Path(config.output_dir)

    def validate_spec(self, spec: BenchmarkSpec) -> str | None:
        bad = validate_single_tokens(self.model, spec.target_token, spec.distractor_token)
        if bad:
            return ", ".join(repr(tok) for tok in bad)
        return None

    def run(self, *, mode: str = "baseline") -> PearlyGatesRun:
        run = PearlyGatesRun(config=self.config.to_dict())
        if self.config.sweep.run_benchmark_suite:
            run.benchmark_outcomes, run.skipped_specs = self.run_benchmark_suite(BENCHMARK_SUITE)
        primary_spec = self.select_primary_spec(run)
        run.primary_spec_id = primary_spec.id
        run.primary_calibrated = self.config.sweep.calibrate_primary and primary_spec.id != self.config.sweep.primary_spec_id
        if self.config.sweep.run_worldline_suite:
            selected, surface_rows, surface_skipped = self.select_worldline_patch_surfaces(WORLDLINE_SUITE)
            run.worldline_surface_rows = surface_rows
            run.worldline_skipped_specs = surface_skipped
            run.worldline_outcomes, benchmark_skipped = self.run_benchmark_suite(selected)
            run.worldline_skipped_specs.extend(benchmark_skipped)
            run.worldline_preference_rows = score_worldline_suite()
            align_rows, align_skipped = self.run_worldline_model_alignment(WORLDLINE_SUITE)
            run.worldline_model_alignment_rows = align_rows
            run.worldline_skipped_specs.extend(align_skipped)
        if self.config.sweep.run_worldline_audit:
            run.worldline_audit_rows = audit_worldline_cases()
        if self.config.sweep.run_primary:
            run.primary = self.run_primary(primary_spec)
        if self.config.sweep.run_falsifications and run.primary is not None:
            rows, robustness = self.run_falsifications(PROMPT_VARIANTS)
            run.falsification_rows = rows
            run.robustness = robustness
        if self.config.sweep.run_stress:
            run.stress_rows = self.run_stress(AUTO_STRESS_PAIRS)
        if mode in {"frontier", "all"} or self.config.frontier.enabled:
            self.run_frontier_blocks(run, primary_spec)
        if (
            mode in {"milestone", "all"}
            or self.config.milestone.enabled
            or self.config.milestone.frozen_attn
            or self.config.milestone.attention_path
            or self.config.milestone.saelens
        ):
            self.run_milestone_blocks(run, mode, primary_spec)
        self.export(run)
        return run

    def select_primary_spec(self, run: PearlyGatesRun) -> BenchmarkSpec:
        configured = self._spec_by_id(self.config.sweep.primary_spec_id)
        if not self.config.sweep.calibrate_primary:
            return configured
        candidates = [
            row
            for row in run.benchmark_outcomes
            if not row.inverted_gap and not row.thin_gap_warn and row.clean_tgt > row.corrupt_tgt
        ]
        if not candidates:
            return configured
        best = max(
            candidates,
            key=lambda row: (
                row.clean_tgt - row.corrupt_tgt,
                row.margin_clean - row.margin_corrupt,
            ),
        )
        return self._spec_by_id(best.benchmark_id)

    def _spec_by_id(self, spec_id: str) -> BenchmarkSpec:
        for spec in BENCHMARK_SUITE:
            if spec.id == spec_id:
                return spec
        raise KeyError(f"no benchmark spec with id={spec_id!r}")

    def run_benchmark_suite(self, specs: Sequence[BenchmarkSpec]) -> tuple[list[BenchmarkOutcome], list[dict[str, Any]]]:
        outcomes: list[BenchmarkOutcome] = []
        skipped: list[dict[str, Any]] = []
        for spec in specs:
            problem = self.validate_spec(spec)
            if problem:
                skipped.append({"id": spec.id, "reason": f"not single-token: {problem}"})
                continue
            outcome = benchmark_quick(self.model, spec, min_abs_target_gap=self.config.sweep.min_abs_target_gap)
            if outcome is None:
                skipped.append({"id": spec.id, "reason": "token validation failed"})
            else:
                outcomes.append(outcome)
        return outcomes, skipped

    def select_worldline_patch_surfaces(
        self,
        specs: Sequence[BenchmarkSpec],
    ) -> tuple[list[BenchmarkSpec], list[dict[str, Any]], list[dict[str, Any]]]:
        selected_specs: list[BenchmarkSpec] = []
        rows: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        for spec in specs:
            bad = validate_single_tokens(self.model, spec.target_token, spec.distractor_token)
            if bad:
                skipped.append({"id": spec.id, "reason": f"surface selection not single-token: {bad}"})
                continue
            clean_logits, _ = self.model.run_with_cache(spec.clean_prompt)
            clean_tgt = token_logit(self.model, clean_logits, spec.target_token)
            clean_dist = token_logit(self.model, clean_logits, spec.distractor_token)
            clean_margin = clean_tgt - clean_dist
            spec_rows: list[dict[str, Any]] = []
            for candidate in worldline_corrupt_candidates(spec):
                corrupt_logits, _ = self.model.run_with_cache(candidate.corrupt_prompt)
                corrupt_tgt = token_logit(self.model, corrupt_logits, spec.target_token)
                corrupt_dist = token_logit(self.model, corrupt_logits, spec.distractor_token)
                corrupt_margin = corrupt_tgt - corrupt_dist
                target_gap = clean_tgt - corrupt_tgt
                margin_gap = clean_margin - corrupt_margin
                eligible = target_gap >= self.config.sweep.min_abs_target_gap and target_gap > 0.0
                spec_rows.append(
                    {
                        "benchmark_id": spec.id,
                        "candidate": candidate.label,
                        "selected": False,
                        "eligible": eligible,
                        "target_gap": target_gap,
                        "margin_gap": margin_gap,
                        "clean_tgt": clean_tgt,
                        "corrupt_tgt": corrupt_tgt,
                        "clean_margin": clean_margin,
                        "corrupt_margin": corrupt_margin,
                        "corrupt_prompt": candidate.corrupt_prompt,
                    }
                )
            if not spec_rows:
                skipped.append({"id": spec.id, "reason": "no worldline corrupt candidates"})
                continue
            # The selector optimizes for contrast strength specifically by
            # maximizing target_gap. This ensures a strong patch signal,
            # though it may prefer candidates that overwhelm the model over
            # those with more subtle/informative distractor mechanisms.
            best = max(
                spec_rows,
                key=lambda row: (
                    bool(row["eligible"]),
                    float(row["target_gap"]),
                    float(row["margin_gap"]),
                ),
            )
            best["selected"] = True
            rows.extend(spec_rows)
            if not best["eligible"]:
                skipped.append(
                    {
                        "id": spec.id,
                        "reason": (
                            "no patchable worldline corrupt candidate; "
                            f"best={best['candidate']} gap={float(best['target_gap']):+.3f}"
                        ),
                    }
                )
                continue
            selected_specs.append(
                replace(
                    spec,
                    corrupt_prompt=str(best["corrupt_prompt"]),
                    description=f"{spec.description} Selected corrupt candidate: {best['candidate']}.",
                )
            )
        return selected_specs, rows, skipped

    def run_worldline_model_alignment(
        self,
        specs: Sequence[BenchmarkSpec],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        for spec in specs:
            bad = validate_single_tokens(self.model, spec.target_token, spec.distractor_token)
            if bad:
                skipped.append({"id": spec.id, "reason": f"alignment not single-token: {bad}"})
                continue
            logits, _ = self.model.run_with_cache(spec.clean_prompt)
            comparison = compare_worldline_to_model_logits(
                spec,
                model_target_logit=token_logit(self.model, logits, spec.target_token),
                model_distractor_logit=token_logit(self.model, logits, spec.distractor_token),
            )
            rows.append(comparison.to_dict())
        return rows, skipped

    def run_primary(self, spec: BenchmarkSpec) -> PrimaryRun:
        baseline, clean_cache, corrupt_cache, _, _ = run_clean_corrupt(
            self.model,
            spec.clean_prompt,
            spec.corrupt_prompt,
            spec.target_token,
            spec.distractor_token,
        )
        den = sweep_resid_post_denoise(
            self.model,
            spec.corrupt_prompt,
            clean_cache,
            baseline,
            target_token=spec.target_token,
            distractor_token=spec.distractor_token,
            prompt_label="default",
        )
        noise = sweep_resid_post_noise(
            self.model,
            spec.clean_prompt,
            corrupt_cache,
            baseline,
            target_token=spec.target_token,
            distractor_token=spec.distractor_token,
            prompt_label="default",
        )
        mlp: list[PatchResult] = []
        heads: list[PatchResult] = []
        if self.config.sweep.run_mlp:
            mlp = sweep_mlp_out_denoise(
                self.model,
                spec.corrupt_prompt,
                clean_cache,
                baseline,
                target_token=spec.target_token,
                distractor_token=spec.distractor_token,
            )
        if self.config.sweep.run_heads:
            heads = sweep_attn_z_denoise(
                self.model,
                spec.corrupt_prompt,
                clean_cache,
                baseline,
                target_token=spec.target_token,
                distractor_token=spec.distractor_token,
            )

        best_den = best_residual_competitive(self.model, den) or best_result(den)
        best_noise = best_residual_competitive(self.model, noise) or best_result(noise)
        best_mlp = best_result(mlp) if mlp else None
        best_head = best_result(heads) if heads else None
        joint = self._joint_top2_residual(spec, clean_cache, baseline, den)
        return PrimaryRun(
            baseline=baseline,
            resid_denoise=den,
            resid_noise=noise,
            mlp_denoise=mlp,
            head_z_denoise=heads,
            best_resid_denoise=best_den,
            best_resid_noise=best_noise,
            best_mlp=best_mlp,
            best_head=best_head,
            joint_top2_resid=joint,
            benchmark_id=spec.id,
            domain=spec.domain,
        )

    def _joint_top2_residual(self, spec: BenchmarkSpec, clean_cache: Any, baseline: BaselineMetrics, den_rows: Sequence[PatchResult]) -> PatchResult | None:
        pool = [row for row in top_k_scores(den_rows, len(den_rows)) if row.layer != final_residual_layer_idx(self.model)]
        if len(pool) < 2:
            return None
        l1, l2 = pool[0].layer, pool[1].layer
        from .hooks import last_pos_full_patch
        from .patching import patch_metrics

        logits = self.model.run_with_hooks(
            spec.corrupt_prompt,
            fwd_hooks=[
                (f"blocks.{l1}.hook_resid_post", last_pos_full_patch(clean_cache)),
                (f"blocks.{l2}.hook_resid_post", last_pos_full_patch(clean_cache)),
            ],
        )
        target_token_id = self.model.to_single_token(spec.target_token)
        distractor_token_id = self.model.to_single_token(spec.distractor_token)
        tgt, dist, margin, nt, nm = patch_metrics(
            self.model,
            logits,
            target_token_id,
            distractor_token_id,
            baseline,
            direction="denoise",
        )
        return PatchResult(
            site=f"hook_resid_post_joint_top2_L{l1}_L{l2}",
            layer=l1,
            head=None,
            prompt_label=f"L{l1},L{l2}",
            target_logit=tgt,
            distractor_logit=dist,
            logit_margin=margin,
            normalized_effect=nt,
            normalized_margin_effect=nm,
            direction="denoise",
        )

    def run_falsifications(self, variants: Sequence[FalsificationPrompt]) -> tuple[dict[str, list[PatchResult]], Any]:
        rows_by_label: dict[str, list[PatchResult]] = {}
        surfaces: dict[str, tuple[float, float]] = {}
        for variant in variants:
            baseline, clean_cache, _, _, _ = run_clean_corrupt(
                self.model,
                variant.clean,
                variant.corrupt,
                variant.target_token,
                variant.distractor_token,
                cache_corrupt=False,
            )
            rows = sweep_resid_post_denoise(
                self.model,
                variant.corrupt,
                clean_cache,
                baseline,
                target_token=variant.target_token,
                distractor_token=variant.distractor_token,
                prompt_label=variant.label,
            )
            rows_by_label[variant.label] = rows
            surfaces[variant.label] = (baseline.clean_tgt, baseline.corrupt_tgt)
        robustness = explanation_robustness(
            self.model,
            rows_by_label,
            surfaces,
            k=5,
            min_abs_target_gap=self.config.sweep.min_abs_target_gap,
        )
        return rows_by_label, robustness

    def run_stress(self, variants: Sequence[FalsificationPrompt]) -> dict[str, list[PatchResult]]:
        out: dict[str, list[PatchResult]] = {}
        for variant in variants:
            baseline, clean_cache, _, _, _ = run_clean_corrupt(
                self.model,
                variant.clean,
                variant.corrupt,
                variant.target_token,
                variant.distractor_token,
                cache_corrupt=False,
            )
            out[variant.label] = sweep_resid_post_denoise(
                self.model,
                variant.corrupt,
                clean_cache,
                baseline,
                target_token=variant.target_token,
                distractor_token=variant.distractor_token,
                prompt_label=variant.label,
            )
        return out

    def _default_primary_state(self, spec: BenchmarkSpec) -> tuple[BaselineMetrics, Any, Any, BenchmarkSpec, PatchResult, PatchResult]:
        baseline, clean_cache, corrupt_cache, _, _ = run_clean_corrupt(
            self.model,
            spec.clean_prompt,
            spec.corrupt_prompt,
            spec.target_token,
            spec.distractor_token,
        )
        den = sweep_resid_post_denoise(
            self.model,
            spec.corrupt_prompt,
            clean_cache,
            baseline,
            target_token=spec.target_token,
            distractor_token=spec.distractor_token,
        )
        noise = sweep_resid_post_noise(
            self.model,
            spec.clean_prompt,
            corrupt_cache,
            baseline,
            target_token=spec.target_token,
            distractor_token=spec.distractor_token,
        )
        best_den = best_residual_competitive(self.model, den) or best_result(den)
        best_noise = best_residual_competitive(self.model, noise) or best_result(noise)
        return baseline, clean_cache, corrupt_cache, spec, best_den, best_noise

    def run_frontier_blocks(self, run: PearlyGatesRun, primary_spec: BenchmarkSpec) -> None:
        if run.primary is not None:
            spec = primary_spec
            baseline, clean_cache, corrupt_cache, _, _ = run_clean_corrupt(
                self.model,
                spec.clean_prompt,
                spec.corrupt_prompt,
                spec.target_token,
                spec.distractor_token,
            )
            best_den = run.primary.best_resid_denoise or best_result(run.primary.resid_denoise)
        else:
            baseline, clean_cache, corrupt_cache, spec, best_den, _ = self._default_primary_state(primary_spec)
        rank_pairs = self._rank_scaling_pairs()
        prompt_variant_pairs = [(v.clean, v.corrupt) for v in PROMPT_VARIANTS[:8]]
        pairs = prompt_variant_pairs if spec.id == CANONICAL_FRANCE.id else rank_pairs
        run.frontier_subspace = subspace_patch(
            self.model,
            spec.corrupt_prompt,
            clean_cache,
            baseline,
            target_token=spec.target_token,
            distractor_token=spec.distractor_token,
            focal_layer=best_den.layer,
            prompt_pairs_for_contrast=pairs,
            holdout_pairs=0,
            random_trials=self.config.frontier.random_subspace_trials,
            random_seed=self.config.frontier.random_subspace_seed,
        )
        run.frontier_shared_local = shared_local_decomposition(
            self.model,
            best_den.layer,
            pairs,
            shared_rank=self.config.frontier.shared_local_rank,
        )
        if self.config.frontier.subspace_holdout_pairs > 0:
            run.frontier_subspace_holdout = subspace_patch(
                self.model,
                spec.corrupt_prompt,
                clean_cache,
                baseline,
                target_token=spec.target_token,
                distractor_token=spec.distractor_token,
                focal_layer=best_den.layer,
                prompt_pairs_for_contrast=pairs,
                holdout_pairs=self.config.frontier.subspace_holdout_pairs,
                random_trials=self.config.frontier.random_subspace_trials,
                random_seed=self.config.frontier.random_subspace_seed,
            )
        if self.config.frontier.rank_scaling:
            run.frontier_rank_scaling = rank_scaling_curve(
                self.model,
                spec.corrupt_prompt,
                clean_cache,
                baseline,
                target_token=spec.target_token,
                distractor_token=spec.distractor_token,
                focal_layer=best_den.layer,
                prompt_pairs_for_contrast=rank_pairs,
                ranks=self.config.frontier.rank_scaling_ranks,
                holdout_pairs=self.config.frontier.subspace_holdout_pairs,
                random_trials=self.config.frontier.random_subspace_trials,
                random_seed=self.config.frontier.random_subspace_seed,
            )
        if self.config.frontier.pairwise_cos:
            run.frontier_pairwise_cosines = pairwise_abs_cosines(per_pair_unit_deltas_lastpos(self.model, best_den.layer, pairs))
        worldline_specs = self._selected_worldline_patch_specs() if self.config.sweep.run_worldline_suite else []
        if worldline_specs:
            worldline_pairs = [(worldline.clean_prompt, worldline.corrupt_prompt) for worldline in worldline_specs]
            run.frontier_worldline_shared_local = shared_local_decomposition(
                self.model,
                best_den.layer,
                worldline_pairs,
                shared_rank=self.config.frontier.shared_local_rank,
            )
        if self.config.frontier.layer_profiles:
            self._add_frontier_layer_profiles(run)
        if self.config.frontier.cross_domain_transfer:
            run.frontier_cross_domain_transfer = cross_domain_subspace_transfer(
                self.model,
                specs=self._cross_domain_specs(worldline_specs=worldline_specs),
                fit_domains=self.config.frontier.cross_domain_fit_domains,
                fit_domain_groups=self.config.frontier.cross_domain_fit_groups,
                focal_layer=best_den.layer,
                rank=self.config.frontier.cross_domain_rank,
                min_abs_target_gap=self.config.sweep.min_abs_target_gap,
                include_fit_domain_tests=self.config.frontier.cross_domain_include_fit_domain_tests,
                random_trials=self.config.frontier.random_subspace_trials,
                random_seed=self.config.frontier.random_subspace_seed,
                empirical_null_trials=self.config.frontier.cross_domain_empirical_null_trials,
                empirical_null_seed=self.config.frontier.cross_domain_empirical_null_seed,
            )
            run.frontier_cross_domain_summary = cross_domain_transfer_summary(run.frontier_cross_domain_transfer)
        if self.config.frontier.layer_band_reroute:
            bands = default_layer_bands(
                best_den.layer,
                final_residual_layer_idx(self.model),
                half_width=self.config.frontier.layer_band_half_width,
            )
            summary_rows, patch_rows = layer_band_reroute(
                self.model,
                spec.corrupt_prompt,
                clean_cache,
                baseline,
                target_token=spec.target_token,
                distractor_token=spec.distractor_token,
                bands=bands,
            )
            run.frontier_layer_band_reroute = summary_rows
            run.frontier_layer_band_reroute_rows = patch_rows
        if self.config.frontier.layer_band_rescue:
            rescue_rows: list[LayerBandRescueResult] = []
            rescue_rows.extend(
                self._run_layer_band_rescue_for_spec(
                    spec,
                    baseline=baseline,
                    clean_cache=clean_cache,
                    focal_layer=best_den.layer,
                    prompt_pairs_for_contrast=pairs,
                )
            )
            for rescue_spec in self._layer_band_rescue_specs(primary_spec_id=spec.id):
                rescue_baseline, rescue_clean_cache, _, _, _ = run_clean_corrupt(
                    self.model,
                    rescue_spec.clean_prompt,
                    rescue_spec.corrupt_prompt,
                    rescue_spec.target_token,
                    rescue_spec.distractor_token,
                    cache_corrupt=False,
                )
                denoise_rows = sweep_resid_post_denoise(
                    self.model,
                    rescue_spec.corrupt_prompt,
                    rescue_clean_cache,
                    rescue_baseline,
                    target_token=rescue_spec.target_token,
                    distractor_token=rescue_spec.distractor_token,
                )
                rescue_best = best_residual_competitive(self.model, denoise_rows) or best_result(denoise_rows)
                rescue_pairs = prompt_variant_pairs if rescue_spec.id == CANONICAL_FRANCE.id else rank_pairs
                rescue_rows.extend(
                    self._run_layer_band_rescue_for_spec(
                        rescue_spec,
                        baseline=rescue_baseline,
                        clean_cache=rescue_clean_cache,
                        focal_layer=rescue_best.layer,
                        prompt_pairs_for_contrast=rescue_pairs,
                    )
                )
            run.frontier_layer_band_rescue = rescue_rows
        run.frontier_latent_transfer = tiny_sae_latent_transfer(
            self.model,
            spec.corrupt_prompt,
            clean_cache,
            corrupt_cache,
            baseline,
            target_token=spec.target_token,
            distractor_token=spec.distractor_token,
            focal_layer=best_den.layer,
            prompt_pairs_for_training=pairs[:8],
            steps=self.config.frontier.sae_steps,
            l1=self.config.frontier.sae_l1,
            topk=self.config.frontier.sae_topk,
        )
        exclude = {final_residual_layer_idx(self.model)}
        run.frontier_ranking = ranked_competitive_residual(
            self.model,
            spec.corrupt_prompt,
            clean_cache,
            baseline,
            target_token=spec.target_token,
            distractor_token=spec.distractor_token,
            exclude_layers=exclude,
        )
        run.frontier_attack = fingerprint_attack(
            self.model,
            spec.corrupt_prompt,
            clean_cache,
            baseline,
            target_token=spec.target_token,
            distractor_token=spec.distractor_token,
            exclude_layers=exclude,
            trials=self.config.frontier.attack_trials,
            seed=self.config.frontier.attack_seed,
        )

    def _selected_worldline_patch_specs(self) -> list[BenchmarkSpec]:
        if not self.config.sweep.run_worldline_suite:
            return []
        selected, _surface_rows, _surface_skipped = self.select_worldline_patch_surfaces(WORLDLINE_SUITE)
        return [
            spec
            for spec in selected
            if not validate_single_tokens(self.model, spec.target_token, spec.distractor_token)
        ]

    def _cross_domain_specs(self, *, worldline_specs: Sequence[BenchmarkSpec] | None = None) -> list[BenchmarkSpec]:
        specs = list(BENCHMARK_SUITE)
        specs.extend(worldline_specs if worldline_specs is not None else self._selected_worldline_patch_specs())
        return [
            spec
            for spec in specs
            if not validate_single_tokens(self.model, spec.target_token, spec.distractor_token)
        ]

    def _rank_scaling_pairs(self) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()

        def add(clean: str, corrupt: str) -> None:
            key = (clean, corrupt)
            if key in seen:
                return
            seen.add(key)
            pairs.append(key)

        for spec in BENCHMARK_SUITE:
            add(spec.clean_prompt, spec.corrupt_prompt)
        for variant in PROMPT_VARIANTS:
            add(variant.clean, variant.corrupt)
        for variant in AUTO_STRESS_PAIRS:
            add(variant.clean, variant.corrupt)
        return pairs

    def _layer_band_rescue_specs(self, *, primary_spec_id: str) -> list[BenchmarkSpec]:
        requested = self.config.frontier.layer_band_rescue_surface_ids
        if not requested:
            return []
        lookup = {spec.id: spec for spec in BENCHMARK_SUITE}
        specs: list[BenchmarkSpec] = []
        seen = {primary_spec_id}
        for spec_id in requested:
            if spec_id in seen:
                continue
            spec = lookup.get(spec_id)
            if spec is None:
                continue
            seen.add(spec.id)
            if validate_single_tokens(self.model, spec.target_token, spec.distractor_token):
                continue
            specs.append(spec)
        return specs

    def _run_layer_band_rescue_for_spec(
        self,
        spec: BenchmarkSpec,
        *,
        baseline: BaselineMetrics,
        clean_cache: Any,
        focal_layer: int,
        prompt_pairs_for_contrast: Sequence[tuple[str, str]],
    ) -> list[LayerBandRescueResult]:
        bands = default_layer_bands(
            focal_layer,
            final_residual_layer_idx(self.model),
            half_width=self.config.frontier.layer_band_half_width,
        )
        return layer_band_ablate_and_rescue(
            self.model,
            spec.corrupt_prompt,
            clean_cache,
            baseline,
            target_token=spec.target_token,
            distractor_token=spec.distractor_token,
            bands=bands,
            prompt_pairs_for_contrast=prompt_pairs_for_contrast,
            rank=self.config.frontier.layer_band_rescue_rank,
            surface_id=spec.id,
            surface_domain=spec.domain,
            focal_layer=focal_layer,
        )

    def _add_frontier_layer_profiles(self, run: PearlyGatesRun) -> None:
        competitive_layers = final_residual_layer_idx(self.model)
        if competitive_layers <= 0 or run.primary is None:
            return
        primary_label = "canonical" if run.primary.benchmark_id == CANONICAL_FRANCE.id else "primary"
        label_to_rows: dict[str, list[PatchResult]] = {
            primary_label: [
                row for row in run.primary.resid_denoise if row.layer < competitive_layers
            ]
        }
        for label, rows in run.falsification_rows.items():
            label_to_rows[label] = [row for row in rows if row.layer < competitive_layers]
        run.frontier_layer_profiles = [
            layer_profile_from_results(label, rows, n_layers=competitive_layers)
            for label, rows in label_to_rows.items()
        ]
        canonical_rows = label_to_rows.get(primary_label, [])
        run.frontier_layer_profile_distances = [
            layer_profile_distance(
                primary_label,
                canonical_rows,
                label,
                rows,
                n_layers=competitive_layers,
            )
            for label, rows in label_to_rows.items()
            if label != "canonical"
        ]

    def run_milestone_blocks(self, run: PearlyGatesRun, mode: str, primary_spec: BenchmarkSpec) -> None:
        spec = primary_spec
        baseline, clean_cache, corrupt_cache, _, _ = run_clean_corrupt(
            self.model,
            spec.clean_prompt,
            spec.corrupt_prompt,
            spec.target_token,
            spec.distractor_token,
        )
        default_layer = 0
        if run.primary and run.primary.best_head:
            default_layer = run.primary.best_head.layer
        layers = self.config.milestone.frozen_attn_layers or [default_layer]
        if self.config.milestone.frozen_attn or self.config.milestone.enabled or mode == "all":
            run.frozen_attention = frozen_attention_patch(
                self.model,
                spec.corrupt_prompt,
                clean_cache,
                baseline,
                target_token=spec.target_token,
                distractor_token=spec.distractor_token,
                layers=layers,
            )
        if self.config.milestone.attention_path or self.config.milestone.enabled or mode == "all":
            run.attention_path_results = attention_path_interventions(
                self.model,
                spec.corrupt_prompt,
                clean_cache,
                baseline,
                target_token=spec.target_token,
                distractor_token=spec.distractor_token,
                layers=layers,
                components=self.config.milestone.attention_path_components,
            )
        # Pretrained SAEs are model- and hook-specific, so keep this explicitly
        # opt-in even when --mode all is used for the generic milestone suite.
        if self.config.milestone.saelens or self.config.milestone.enabled:
            run.saelens_transfer = saelens_topk_transfer(
                self.model,
                spec.corrupt_prompt,
                clean_cache,
                corrupt_cache,
                baseline,
                target_token=spec.target_token,
                distractor_token=spec.distractor_token,
                release=self.config.milestone.sae_release,
                sae_id=self.config.milestone.sae_id,
                disk=self.config.milestone.sae_disk,
                dtype=self.config.milestone.sae_dtype,
                topk=self.config.milestone.saelens_topk,
            )

    def export(self, run: PearlyGatesRun) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.config.sweep.export_json:
            write_json(self.output_dir / "run.json", run)
        if self.config.sweep.export_csv:
            if run.benchmark_outcomes:
                write_csv(self.output_dir / "benchmarks.csv", [row.to_dict() for row in run.benchmark_outcomes])
            if run.worldline_outcomes:
                write_csv(self.output_dir / "worldline_benchmarks.csv", [row.to_dict() for row in run.worldline_outcomes])
            if run.worldline_surface_rows:
                write_csv(self.output_dir / "worldline_patch_surfaces.csv", run.worldline_surface_rows)
            if run.worldline_preference_rows:
                write_csv(self.output_dir / "worldline_preferences.csv", run.worldline_preference_rows)
            if run.worldline_model_alignment_rows:
                write_csv(self.output_dir / "worldline_model_alignment.csv", run.worldline_model_alignment_rows)
            if run.worldline_audit_rows:
                write_csv(self.output_dir / "worldline_audit.csv", run.worldline_audit_rows)
            if run.primary is not None:
                write_csv(self.output_dir / "primary_resid_denoise.csv", [row.to_dict() for row in run.primary.resid_denoise])
                write_csv(self.output_dir / "primary_resid_noise.csv", [row.to_dict() for row in run.primary.resid_noise])
                write_csv(self.output_dir / "primary_mlp_denoise.csv", [row.to_dict() for row in run.primary.mlp_denoise])
                write_csv(self.output_dir / "primary_head_z_denoise.csv", [row.to_dict() for row in run.primary.head_z_denoise])
            if run.falsification_rows:
                all_rows = [row.to_dict() for rows in run.falsification_rows.values() for row in rows]
                write_csv(self.output_dir / "falsifications.csv", all_rows)
            if run.stress_rows:
                all_rows = [row.to_dict() for rows in run.stress_rows.values() for row in rows]
                write_csv(self.output_dir / "template_stress.csv", all_rows)
            if run.frontier_pairwise_cosines:
                write_csv(
                    self.output_dir / "frontier_pairwise_cosines.csv",
                    [
                        {"left": left, "right": right, "abs_cosine": cosine}
                        for left, right, cosine in run.frontier_pairwise_cosines
                    ],
                )
            if run.frontier_subspace:
                write_csv(self.output_dir / "frontier_subspace.csv", [run.frontier_subspace.to_dict()])
            if run.frontier_subspace_holdout:
                write_csv(
                    self.output_dir / "frontier_subspace_holdout.csv",
                    [run.frontier_subspace_holdout.to_dict()],
                )
            if run.frontier_rank_scaling:
                write_csv(
                    self.output_dir / "frontier_rank_scaling.csv",
                    [row.to_dict() for row in run.frontier_rank_scaling],
                )
            if run.frontier_shared_local:
                write_csv(
                    self.output_dir / "frontier_shared_local.csv",
                    [run.frontier_shared_local.to_dict()],
                )
            if run.frontier_worldline_shared_local:
                write_csv(
                    self.output_dir / "frontier_worldline_shared_local.csv",
                    [run.frontier_worldline_shared_local.to_dict()],
                )
            if run.frontier_layer_profiles:
                write_csv(
                    self.output_dir / "frontier_layer_profiles.csv",
                    [row.to_dict() for row in run.frontier_layer_profiles],
                )
            if run.frontier_layer_profile_distances:
                write_csv(
                    self.output_dir / "frontier_layer_profile_distances.csv",
                    [row.to_dict() for row in run.frontier_layer_profile_distances],
                )
            if run.frontier_cross_domain_transfer:
                write_csv(
                    self.output_dir / "frontier_cross_domain_transfer.csv",
                    [row.to_dict() for row in run.frontier_cross_domain_transfer],
                )
            if run.frontier_cross_domain_summary:
                write_csv(
                    self.output_dir / "frontier_cross_domain_summary.csv",
                    [row.to_dict() for row in run.frontier_cross_domain_summary],
                )
            if run.frontier_layer_band_reroute:
                write_csv(
                    self.output_dir / "frontier_layer_band_reroute.csv",
                    [row.to_dict() for row in run.frontier_layer_band_reroute],
                )
            if run.frontier_layer_band_reroute_rows:
                write_csv(
                    self.output_dir / "frontier_layer_band_reroute_rows.csv",
                    [row.to_dict() for row in run.frontier_layer_band_reroute_rows],
                )
            if run.frontier_layer_band_rescue:
                write_csv(
                    self.output_dir / "frontier_layer_band_rescue.csv",
                    [row.to_dict() for row in run.frontier_layer_band_rescue],
                )
            if run.frontier_ranking:
                write_csv(
                    self.output_dir / "frontier_residual_ranking.csv",
                    [
                        {"layer": layer, "nt": nt, "nm": nm}
                        for layer, nt, nm in run.frontier_ranking
                    ],
                )
            if run.frontier_latent_transfer:
                write_csv(
                    self.output_dir / "frontier_latent_transfer.csv",
                    [run.frontier_latent_transfer.to_dict()],
                )
            if run.frontier_attack:
                write_csv(self.output_dir / "frontier_attack.csv", [run.frontier_attack.to_dict()])
            if run.attention_path_results:
                write_csv(
                    self.output_dir / "attention_path_interventions.csv",
                    [row.to_dict() for row in run.attention_path_results],
                )
            if run.saelens_transfer:
                write_csv(self.output_dir / "saelens_transfer.csv", [run.saelens_transfer.to_dict()])
