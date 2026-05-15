"""Cross-model basis-coordinate alignment diagnostics."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class CcaSummary:
    n: int
    rank: int
    cca1: float
    mean_topk: float
    null_mean_topk: float
    null_sd_topk: float
    z_topk: float
    p_topk: float


def cca_rank_for_n(n_rows: int, requested_rank: int, left_rank: int, right_rank: int) -> int:
    """Choose a conservative CCA rank for a matched-surface matrix."""
    if n_rows < 3:
        return 0
    return max(1, min(int(requested_rank), int(left_rank), int(right_rank), int(n_rows) - 2))


def canonical_correlations(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    ridge: float = 1e-4,
    eps: float = 1e-12,
) -> list[float]:
    """Return regularized CCA correlations between two row-matched matrices.

    Rows are matched surfaces. Columns are basis coordinates in each model's
    native residual basis. This compares coordinate signatures, not raw residual
    vectors, so it is valid across models with different residual widths.
    """
    x = _as_float_matrix(left)
    y = _as_float_matrix(right)
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"row mismatch: {x.shape[0]} != {y.shape[0]}")
    n = int(x.shape[0])
    if n < 3 or x.shape[1] == 0 or y.shape[1] == 0:
        return []

    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    denom = float(max(1, n - 1))
    sxx = (x.T @ x) / denom
    syy = (y.T @ y) / denom
    sxy = (x.T @ y) / denom
    ix = torch.eye(sxx.shape[0], dtype=torch.float64)
    iy = torch.eye(syy.shape[0], dtype=torch.float64)
    wx = _inverse_sqrt(sxx + float(ridge) * ix, eps=eps)
    wy = _inverse_sqrt(syy + float(ridge) * iy, eps=eps)
    vals = torch.linalg.svdvals(wx @ sxy @ wy)
    return [max(0.0, min(1.0, float(v.item()))) for v in vals]


def permutation_cca_summary(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    trials: int = 200,
    seed: int = 0,
    top_k: int = 3,
    ridge: float = 1e-4,
) -> CcaSummary:
    """Compare matched CCA against a row-permutation null."""
    x = _as_float_matrix(left)
    y = _as_float_matrix(right)
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"row mismatch: {x.shape[0]} != {y.shape[0]}")
    corrs = canonical_correlations(x, y, ridge=ridge)
    if not corrs:
        return CcaSummary(
            n=int(x.shape[0]),
            rank=min(int(x.shape[1]), int(y.shape[1])),
            cca1=float("nan"),
            mean_topk=float("nan"),
            null_mean_topk=float("nan"),
            null_sd_topk=float("nan"),
            z_topk=float("nan"),
            p_topk=float("nan"),
        )
    kk = max(1, min(int(top_k), len(corrs)))
    observed = statistics.mean(corrs[:kk])
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    null_values: list[float] = []
    for _ in range(max(0, int(trials))):
        perm = torch.randperm(x.shape[0], generator=gen)
        perm_corrs = canonical_correlations(x, y[perm], ridge=ridge)
        if perm_corrs:
            null_values.append(statistics.mean(perm_corrs[:kk]))
    null_mean = statistics.mean(null_values) if null_values else float("nan")
    null_sd = statistics.stdev(null_values) if len(null_values) > 1 else 0.0
    z = (observed - null_mean) / null_sd if math.isfinite(null_sd) and null_sd > 1e-12 else float("nan")
    p = (
        (1.0 + sum(1 for value in null_values if value >= observed)) / (1.0 + len(null_values))
        if null_values
        else float("nan")
    )
    return CcaSummary(
        n=int(x.shape[0]),
        rank=min(int(x.shape[1]), int(y.shape[1])),
        cca1=corrs[0],
        mean_topk=observed,
        null_mean_topk=null_mean,
        null_sd_topk=null_sd,
        z_topk=z,
        p_topk=p,
    )


def _as_float_matrix(value: torch.Tensor) -> torch.Tensor:
    if value.ndim != 2:
        raise ValueError(f"expected a 2D matrix, got shape={tuple(value.shape)}")
    return value.detach().cpu().to(dtype=torch.float64)


def _inverse_sqrt(matrix: torch.Tensor, *, eps: float) -> torch.Tensor:
    vals, vecs = torch.linalg.eigh(matrix)
    vals = torch.clamp(vals, min=float(eps))
    return vecs @ torch.diag(torch.rsqrt(vals)) @ vecs.T

