"""High-level orchestration for PearlyGates experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .config import RunConfig
from .frontier import (
    FingerprintAttackResult,
    LatentTransferResult,
    SubspacePatchResult,
    fingerprint_attack,
    pairwise_abs_cosines,
    per_pair_unit_deltas_lastpos,
    ranked_competitive_residual,
    subspace_patch,
    tiny_sae_latent_transfer,
)
from .metrics import BaselineMetrics, BenchmarkOutcome, PatchResult
from .milestone import FrozenAttentionResult, SaeLensTransferResult, frozen_attention_patch, saelens_topk_transfer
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
from .specs import AUTO_STRESS_PAIRS, BENCHMARK_SUITE, CANONICAL_FRANCE, PROMPT_VARIANTS, BenchmarkSpec, FalsificationPrompt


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


@dataclass
class PearlyGatesRun:
    config: dict[str, Any]
    skipped_specs: list[dict[str, Any]] = field(default_factory=list)
    benchmark_outcomes: list[BenchmarkOutcome] = field(default_factory=list)
    primary: PrimaryRun | None = None
    falsification_rows: dict[str, list[PatchResult]] = field(default_factory=dict)
    robustness: Any | None = None
    stress_rows: dict[str, list[PatchResult]] = field(default_factory=dict)
    frontier_subspace: SubspacePatchResult | None = None
    frontier_pairwise_cosines: list[tuple[int, int, float]] = field(default_factory=list)
    frontier_latent_transfer: LatentTransferResult | None = None
    frontier_ranking: list[tuple[int, float, float]] = field(default_factory=list)
    frontier_attack: FingerprintAttackResult | None = None
    frozen_attention: FrozenAttentionResult | None = None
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
        if self.config.sweep.run_primary:
            run.primary = self.run_primary(CANONICAL_FRANCE)
        if self.config.sweep.run_falsifications and run.primary is not None:
            rows, robustness = self.run_falsifications(PROMPT_VARIANTS)
            run.falsification_rows = rows
            run.robustness = robustness
        if self.config.sweep.run_stress:
            run.stress_rows = self.run_stress(AUTO_STRESS_PAIRS)
        if mode in {"frontier", "all"} or self.config.frontier.enabled:
            self.run_frontier_blocks(run)
        if mode in {"milestone", "all"} or self.config.milestone.enabled:
            self.run_milestone_blocks(run)
        self.export(run)
        return run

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
        tgt, dist, margin, nt, nm = patch_metrics(
            self.model,
            logits,
            spec.target_token,
            spec.distractor_token,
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

    def _default_primary_state(self) -> tuple[BaselineMetrics, Any, Any, BenchmarkSpec, PatchResult, PatchResult]:
        spec = CANONICAL_FRANCE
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

    def run_frontier_blocks(self, run: PearlyGatesRun) -> None:
        if run.primary is not None:
            spec = CANONICAL_FRANCE
            baseline, clean_cache, corrupt_cache, _, _ = run_clean_corrupt(
                self.model,
                spec.clean_prompt,
                spec.corrupt_prompt,
                spec.target_token,
                spec.distractor_token,
            )
            best_den = run.primary.best_resid_denoise or best_result(run.primary.resid_denoise)
        else:
            baseline, clean_cache, corrupt_cache, spec, best_den, _ = self._default_primary_state()
        pairs = [(v.clean, v.corrupt) for v in PROMPT_VARIANTS[:8]]
        run.frontier_subspace = subspace_patch(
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
        if self.config.frontier.pairwise_cos:
            run.frontier_pairwise_cosines = pairwise_abs_cosines(per_pair_unit_deltas_lastpos(self.model, best_den.layer, pairs))
        run.frontier_latent_transfer = tiny_sae_latent_transfer(
            self.model,
            spec.corrupt_prompt,
            clean_cache,
            corrupt_cache,
            baseline,
            target_token=spec.target_token,
            distractor_token=spec.distractor_token,
            focal_layer=best_den.layer,
            prompt_pairs_for_training=pairs,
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

    def run_milestone_blocks(self, run: PearlyGatesRun) -> None:
        spec = CANONICAL_FRANCE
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
        if self.config.milestone.frozen_attn or self.config.milestone.enabled:
            run.frozen_attention = frozen_attention_patch(
                self.model,
                spec.corrupt_prompt,
                clean_cache,
                baseline,
                target_token=spec.target_token,
                distractor_token=spec.distractor_token,
                layers=layers,
            )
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
