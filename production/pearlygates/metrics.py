"""Metric definitions used across activation-patching sweeps."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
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
    score: float = field(init=False)

    def __post_init__(self) -> None:
        if is_number(self.normalized_effect):
            object.__setattr__(self, "score", self.normalized_effect)
        elif is_number(self.normalized_margin_effect):
            object.__setattr__(self, "score", self.normalized_margin_effect)
        else:
            object.__setattr__(self, "score", float("-inf"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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


def transfer_efficiency(subspace_effect: float, full_donor_effect: float, *, eps: float = 1e-9) -> float:
    """Fraction of full-donor recovery captured by a restricted intervention."""
    if not is_number(subspace_effect) or not is_number(full_donor_effect):
        return float("nan")
    if abs(full_donor_effect) < eps:
        return float("nan")
    return subspace_effect / full_donor_effect


def positive_score_distribution(scores: Sequence[float], *, eps: float = 1e-12) -> list[float]:
    """Normalize finite positive scores into a probability distribution."""
    clipped = [max(0.0, float(score)) if is_number(float(score)) else 0.0 for score in scores]
    total = sum(clipped)
    if total <= eps:
        return [0.0 for _ in clipped]
    return [score / total for score in clipped]


def shannon_entropy(weights: Sequence[float], *, eps: float = 1e-12) -> float:
    return -sum(float(w) * math.log(float(w)) for w in weights if float(w) > eps)


def normalized_entropy(weights: Sequence[float], *, eps: float = 1e-12) -> float:
    active = [float(w) for w in weights if float(w) > eps]
    if len(active) <= 1:
        return 0.0
    return shannon_entropy(active, eps=eps) / math.log(len(active))


def effective_support(weights: Sequence[float], *, eps: float = 1e-12) -> float:
    active = [float(w) for w in weights if float(w) > eps]
    if not active:
        return 0.0
    return math.exp(shannon_entropy(active, eps=eps))


def kl_divergence(p: Sequence[float], q: Sequence[float], *, eps: float = 1e-12) -> float:
    if len(p) != len(q):
        raise ValueError("distributions must have equal length")
    total = 0.0
    for pi, qi in zip(p, q, strict=True):
        pp = float(pi)
        if pp <= eps:
            continue
        total += pp * math.log(pp / max(float(qi), eps))
    return total


def earth_mover_distance_1d(p: Sequence[float], q: Sequence[float]) -> float:
    """First Wasserstein distance on ordered unit-spaced layer bins."""
    if len(p) != len(q):
        raise ValueError("distributions must have equal length")
    carry = 0.0
    total = 0.0
    for pi, qi in zip(p, q, strict=True):
        carry += float(pi) - float(qi)
        total += abs(carry)
    return total
