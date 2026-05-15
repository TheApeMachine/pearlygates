"""Configuration loading for PearlyGates runs."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

Mode = Literal["baseline", "frontier", "milestone", "all"]


@dataclass(frozen=True)
class ModelConfig:
    name: str = "meta-llama/Llama-3.2-1B-Instruct"
    device: str = "auto"
    dtype: str = "auto"
    no_processing: bool = True
    trust_remote_code: bool = False
    loader: str = "auto"
    n_layers: int | None = None
    n_ctx: int | None = None


@dataclass(frozen=True)
class SweepConfig:
    top_k: int = 10
    top_k_heads: int = 15
    min_abs_target_gap: float = 1.5
    primary_spec_id: str = "geo_france_canonical"
    calibrate_primary: bool = False
    run_benchmark_suite: bool = True
    run_worldline_suite: bool = False
    run_worldline_audit: bool = True
    run_primary: bool = True
    run_mlp: bool = True
    run_heads: bool = True
    run_falsifications: bool = True
    run_stress: bool = True
    export_json: bool = True
    export_csv: bool = True


@dataclass(frozen=True)
class FrontierConfig:
    enabled: bool = False
    random_subspace_trials: int = 3
    random_subspace_seed: int = 0
    subspace_holdout_pairs: int = 0
    rank_scaling: bool = True
    rank_scaling_ranks: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32])
    shared_local_rank: int = 1
    pairwise_cos: bool = True
    layer_profiles: bool = True
    cross_domain_transfer: bool = False
    cross_domain_fit_domains: list[str] = field(default_factory=lambda: ["geography"])
    cross_domain_fit_groups: list[list[str]] = field(default_factory=list)
    cross_domain_rank: int = 8
    cross_domain_include_fit_domain_tests: bool = False
    cross_domain_empirical_null_trials: int = 3
    cross_domain_empirical_null_seed: int = 0
    layer_band_reroute: bool = False
    layer_band_rescue: bool = False
    layer_band_rescue_rank: int = 8
    layer_band_rescue_surface_ids: list[str] = field(default_factory=list)
    layer_band_half_width: int = 2
    sae_steps: int = 280
    sae_l1: float = 5e-3
    sae_topk: int = 32
    attack_trials: int = 26
    attack_seed: int = 0


@dataclass(frozen=True)
class MilestoneConfig:
    enabled: bool = False
    frozen_attn: bool = False
    attention_path: bool = False
    saelens: bool = False
    frozen_attn_layers: list[int] = field(default_factory=list)
    attention_path_components: list[str] = field(
        default_factory=lambda: ["pattern", "value", "q", "k", "qk", "qkv", "pattern_value", "z"]
    )
    saelens_topk: int = 32
    sae_release: str = ""
    sae_id: str = ""
    sae_disk: str = ""
    sae_dtype: str = "float32"


@dataclass(frozen=True)
class RunConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    frontier: FrontierConfig = field(default_factory=FrontierConfig)
    milestone: MilestoneConfig = field(default_factory=MilestoneConfig)
    output_dir: str = "runs/latest"
    source_snapshot: bool = True

    @staticmethod
    def from_mapping(data: dict[str, Any]) -> RunConfig:
        def build(cls, key: str):
            raw = data.get(key, {}) or {}
            if not isinstance(raw, dict):
                raise TypeError(f"config section {key!r} must be a mapping")
            return cls(**raw)

        return RunConfig(
            model=build(ModelConfig, "model"),
            sweep=build(SweepConfig, "sweep"),
            frontier=build(FrontierConfig, "frontier"),
            milestone=build(MilestoneConfig, "milestone"),
            output_dir=str(data.get("output_dir", "runs/latest")),
            source_snapshot=bool(data.get("source_snapshot", True)),
        )

    @staticmethod
    def load(path: str | Path | None) -> RunConfig:
        if path is None:
            return RunConfig()
        p = Path(path)
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise TypeError("top-level config must be a mapping")
        return RunConfig.from_mapping(data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def apply_env(self) -> None:
        """Mirror config into the legacy environment knobs for optional blocks."""
        os.environ["PG_RANDOM_SUBSPACE_TRIALS"] = str(self.frontier.random_subspace_trials)
        os.environ["PG_RANDOM_SUBSPACE_SEED"] = str(self.frontier.random_subspace_seed)
        os.environ["PG_SUBSPACE_HOLDOUT_PAIRS"] = str(self.frontier.subspace_holdout_pairs)
        os.environ["PG_RANK_SCALING"] = "1" if self.frontier.rank_scaling else "0"
        os.environ["PG_RANK_SCALING_RANKS"] = ",".join(map(str, self.frontier.rank_scaling_ranks))
        os.environ["PG_SHARED_LOCAL_RANK"] = str(self.frontier.shared_local_rank)
        os.environ["PG_FRONTIER_PAIRWISE_COS"] = "1" if self.frontier.pairwise_cos else "0"
        os.environ["PG_LAYER_PROFILES"] = "1" if self.frontier.layer_profiles else "0"
        os.environ["PG_CROSS_DOMAIN_TRANSFER"] = "1" if self.frontier.cross_domain_transfer else "0"
        os.environ["PG_CROSS_DOMAIN_FIT_DOMAINS"] = ",".join(self.frontier.cross_domain_fit_domains)
        os.environ["PG_CROSS_DOMAIN_FIT_GROUPS"] = ";".join(
            ",".join(group) for group in self.frontier.cross_domain_fit_groups
        )
        os.environ["PG_CROSS_DOMAIN_RANK"] = str(self.frontier.cross_domain_rank)
        os.environ["PG_CROSS_DOMAIN_EMPIRICAL_NULL_TRIALS"] = str(self.frontier.cross_domain_empirical_null_trials)
        os.environ["PG_CROSS_DOMAIN_EMPIRICAL_NULL_SEED"] = str(self.frontier.cross_domain_empirical_null_seed)
        os.environ["PG_LAYER_BAND_REROUTE"] = "1" if self.frontier.layer_band_reroute else "0"
        os.environ["PG_LAYER_BAND_RESCUE"] = "1" if self.frontier.layer_band_rescue else "0"
        os.environ["PG_LAYER_BAND_RESCUE_RANK"] = str(self.frontier.layer_band_rescue_rank)
        os.environ["PG_LAYER_BAND_RESCUE_SURFACE_IDS"] = ",".join(self.frontier.layer_band_rescue_surface_ids)
        os.environ["PG_LAYER_BAND_HALF_WIDTH"] = str(self.frontier.layer_band_half_width)
        os.environ["PG_SAE_STEPS"] = str(self.frontier.sae_steps)
        os.environ["PG_SAE_L1"] = str(self.frontier.sae_l1)
        os.environ["PG_SAE_TOPK"] = str(self.frontier.sae_topk)
        os.environ["PG_ATTACK_TRIALS"] = str(self.frontier.attack_trials)
        os.environ["PG_ATTACK_SEED"] = str(self.frontier.attack_seed)
        if self.milestone.frozen_attn_layers:
            os.environ["PG_FROZEN_ATTN_LAYER"] = ",".join(map(str, self.milestone.frozen_attn_layers))
        os.environ["PG_ATTENTION_PATH"] = "1" if self.milestone.attention_path else "0"
        os.environ["PG_ATTENTION_PATH_COMPONENTS"] = ",".join(self.milestone.attention_path_components)
        if self.milestone.sae_release:
            os.environ["PG_SAE_RELEASE"] = self.milestone.sae_release
        if self.milestone.sae_id:
            os.environ["PG_SAE_ID"] = self.milestone.sae_id
        if self.milestone.sae_disk:
            os.environ["PG_SAE_DISK"] = self.milestone.sae_disk
        if self.milestone.sae_dtype:
            os.environ["PG_SAE_DTYPE"] = self.milestone.sae_dtype
