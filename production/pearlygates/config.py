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


@dataclass(frozen=True)
class SweepConfig:
    top_k: int = 10
    top_k_heads: int = 15
    min_abs_target_gap: float = 1.5
    run_benchmark_suite: bool = True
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
    pairwise_cos: bool = True
    sae_steps: int = 280
    sae_l1: float = 5e-3
    sae_topk: int = 32
    attack_trials: int = 26
    attack_seed: int = 0


@dataclass(frozen=True)
class MilestoneConfig:
    enabled: bool = False
    frozen_attn: bool = False
    saelens: bool = False
    frozen_attn_layers: list[int] = field(default_factory=list)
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
    def from_mapping(data: dict[str, Any]) -> "RunConfig":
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
    def load(path: str | Path | None) -> "RunConfig":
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
        os.environ["PG_FRONTIER_PAIRWISE_COS"] = "1" if self.frontier.pairwise_cos else "0"
        os.environ["PG_SAE_STEPS"] = str(self.frontier.sae_steps)
        os.environ["PG_SAE_L1"] = str(self.frontier.sae_l1)
        os.environ["PG_SAE_TOPK"] = str(self.frontier.sae_topk)
        os.environ["PG_ATTACK_TRIALS"] = str(self.frontier.attack_trials)
        os.environ["PG_ATTACK_SEED"] = str(self.frontier.attack_seed)
        if self.milestone.frozen_attn_layers:
            os.environ["PG_FROZEN_ATTN_LAYER"] = ",".join(map(str, self.milestone.frozen_attn_layers))
        if self.milestone.sae_release:
            os.environ["PG_SAE_RELEASE"] = self.milestone.sae_release
        if self.milestone.sae_id:
            os.environ["PG_SAE_ID"] = self.milestone.sae_id
        if self.milestone.sae_disk:
            os.environ["PG_SAE_DISK"] = self.milestone.sae_disk
        if self.milestone.sae_dtype:
            os.environ["PG_SAE_DTYPE"] = self.milestone.sae_dtype
