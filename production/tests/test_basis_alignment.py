import torch

from pearlygates.basis_alignment import canonical_correlations, cca_rank_for_n, permutation_cca_summary


def test_canonical_correlations_detect_matched_coordinates():
    left = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.0, -1.0],
            [1.0, 1.0],
        ]
    )
    right = left @ torch.tensor([[0.8, -0.6], [0.6, 0.8]])
    corrs = canonical_correlations(left, right, ridge=1e-6)
    assert len(corrs) == 2
    assert corrs[0] > 0.99
    assert corrs[1] > 0.99


def test_permutation_summary_reports_positive_alignment_signal():
    xs = torch.linspace(-1.0, 1.0, 12)
    left = torch.stack([xs, xs.square()], dim=1)
    right = torch.stack([2.0 * xs + 0.01, -xs.square()], dim=1)
    summary = permutation_cca_summary(left, right, trials=40, seed=0, top_k=1, ridge=1e-5)
    assert summary.n == 12
    assert summary.cca1 > 0.99
    assert summary.mean_topk > summary.null_mean_topk
    assert summary.p_topk < 0.2


def test_cca_rank_for_n_keeps_rows_in_reserve():
    assert cca_rank_for_n(2, 8, 8, 8) == 0
    assert cca_rank_for_n(5, 8, 8, 8) == 3
    assert cca_rank_for_n(20, 8, 4, 7) == 4

