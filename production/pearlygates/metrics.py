"""Metric definitions used across activation-patching sweeps."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class BaselineMetrics:
    clean_tgt: float
    corrupt_tgt: float
    clean_dist: float
    corrupt_dist: float
    clean_margin: float
    corrupt_margin: float

    @property
    def target_gap(self) -> float:
        return self.clean_tgt - self.corrupt_tgt

    @property
    def margin_gap(self) -> float:
        return self.clean_margin - self.corrupt_margin

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class PatchResult:
    site: str
    layer: int
    target_logit: float
    distractor_logit: float
    logit_margin: float
    normalized_effect: float
    normalized_margin_effect: float
    head: int | None = None
    prompt_label: str | None = None
    direction: str = "denoise"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def score(self) -> float:
        if is_number(self.normalized_effect):
            return self.normalized_effect
        return self.logit_margin


@dataclass(frozen=True)
class BenchmarkOutcome:
    benchmark_id: str
    domain: str
    clean_tgt: float
    corrupt_tgt: float
    margin_clean: float
    margin_corrupt: float
    top_den_layer: int
    top_den_norm: float
    top_den_norm_margin: float
    top_noise_layer: int
    top_noise_norm: float
    top_noise_norm_margin: float
    thin_gap_warn: bool
    inverted_gap: bool
    denoise_nt_nm_conflict: bool
    noise_nt_nm_conflict: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_number(x: float) -> bool:
    return not (math.isnan(x) or math.isinf(x))


def normalized_denoise(patched_tgt: float, corrupt_tgt: float, clean_tgt: float) -> float:
    denom = clean_tgt - corrupt_tgt
    if abs(denom) < 1e-9 or denom <= 0:
        return float("nan")
    return (patched_tgt - corrupt_tgt) / denom


def normalized_noise(patched_tgt: float, corrupt_tgt: float, clean_tgt: float) -> float:
    denom = clean_tgt - corrupt_tgt
    if abs(denom) < 1e-9 or denom <= 0:
        return float("nan")
    return (clean_tgt - patched_tgt) / denom


def normalized_denoise_margin(
    patched_margin: float,
    corrupt_margin: float,
    clean_margin: float,
) -> float:
    denom = clean_margin - corrupt_margin
    if abs(denom) < 1e-9 or denom <= 0:
        return float("nan")
    return (patched_margin - corrupt_margin) / denom


def normalized_noise_margin(
    patched_margin: float,
    corrupt_margin: float,
    clean_margin: float,
) -> float:
    denom = clean_margin - corrupt_margin
    if abs(denom) < 1e-9 or denom <= 0:
        return float("nan")
    return (clean_margin - patched_margin) / denom


def robustness_surface_eligible(
    clean_tgt: float,
    corrupt_tgt: float,
    *,
    min_abs_gap: float,
) -> bool:
    if corrupt_tgt >= clean_tgt - 1e-9:
        return False
    return abs(clean_tgt - corrupt_tgt) >= min_abs_gap


def nt_nm_sign_conflict(nt: float, nm: float) -> bool:
    if not is_number(nt) or not is_number(nm):
        return False
    if nt == 0.0 or nm == 0.0:
        return False
    return (nt > 0.0) != (nm > 0.0)


def jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
