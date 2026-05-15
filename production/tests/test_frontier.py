import torch

from pearlygates.frontier import (
    CrossDomainTransferResult,
    contrast_basis_rows,
    cross_domain_transfer_summary,
    default_layer_bands,
    layer_profile_distance,
    layer_profile_from_results,
    normalize_cross_domain_fit_groups,
    pairwise_abs_cosines,
    random_row_orthonormal_basis,
    shared_local_decomposition_from_deltas,
    singular_rank_metrics,
)
from pearlygates.metrics import PatchResult


def test_contrast_basis_rows_are_row_orthonormal():
    rows = contrast_basis_rows([torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0])], rank=2)
    gram = rows @ rows.T
    assert rows.shape == (2, 3)
    assert torch.allclose(gram, torch.eye(2), atol=1e-5)


def test_random_basis_shape_and_norms():
    gen = torch.Generator().manual_seed(0)
    rows = random_row_orthonormal_basis(dim=5, rank=3, generator=gen)
    assert rows.shape == (3, 5)
    assert torch.allclose(rows @ rows.T, torch.eye(3), atol=1e-5)


def test_singular_rank_metrics_reports_effective_rank_and_cumulative_energy():
    cumulative, entropy_rank, participation_rank = singular_rank_metrics(torch.tensor([2.0, 1.0]))
    assert abs(cumulative[0] - 0.8) < 1e-6
    assert abs(cumulative[-1] - 1.0) < 1e-6
    assert 1.0 < entropy_rank < 2.0
    assert 1.0 < participation_rank < 2.0


def test_pairwise_abs_cosines():
    vecs = [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]), torch.tensor([-1.0, 0.0])]
    rows = pairwise_abs_cosines(vecs)
    assert rows == [(0, 1, 0.0), (0, 2, 1.0), (1, 2, 0.0)]


def test_default_layer_bands_center_on_focal_layer():
    bands = default_layer_bands(12, 15, half_width=2)
    assert bands == [
        ("L12", [12]),
        ("L11-L12", [11, 12]),
        ("L10-L12", [10, 11, 12]),
        ("L10-L14", [10, 11, 12, 13, 14]),
    ]


def test_cross_domain_fit_groups_include_singletons_and_groups():
    groups = normalize_cross_domain_fit_groups(
        ["geography", "literature"],
        [["geography", "literature"], ["geography"]],
    )
    assert groups == [
        ("geography", ["geography"]),
        ("literature", ["literature"]),
        ("geography+literature", ["geography", "literature"]),
    ]


def test_cross_domain_summary_aggregates_eligible_rows():
    rows = [
        CrossDomainTransferResult(
            fit_domain="geography+literature",
            fit_domains="geography,literature",
            n_fit_domains=2,
            test_id="bio_a",
            test_domain="cell_bio",
            layer=12,
            rank=4,
            n_fit=8,
            full_nt=1.0,
            full_nm=1.0,
            subspace_nt=0.6,
            subspace_nm=0.5,
            transfer_nt=0.6,
            transfer_nm=0.5,
            random_nt_mean=0.1,
            random_nt_sd=0.1,
            random_nm_mean=0.0,
            random_nm_sd=0.1,
            empirical_nt_mean=0.3,
            empirical_nt_sd=0.1,
            empirical_nm_mean=0.2,
            empirical_nm_sd=0.1,
            clean_target_gap=2.0,
            clean_margin_gap=1.0,
        ),
        CrossDomainTransferResult(
            fit_domain="geography+literature",
            fit_domains="geography,literature",
            n_fit_domains=2,
            test_id="bio_b",
            test_domain="cell_bio",
            layer=12,
            rank=4,
            n_fit=8,
            full_nt=1.0,
            full_nm=1.0,
            subspace_nt=0.8,
            subspace_nm=0.7,
            transfer_nt=0.8,
            transfer_nm=0.7,
            random_nt_mean=0.2,
            random_nt_sd=0.2,
            random_nm_mean=0.0,
            random_nm_sd=0.2,
            empirical_nt_mean=0.4,
            empirical_nt_sd=0.1,
            empirical_nm_mean=0.2,
            empirical_nm_sd=0.2,
            clean_target_gap=4.0,
            clean_margin_gap=2.0,
        ),
        CrossDomainTransferResult(
            fit_domain="geography+literature",
            fit_domains="geography,literature",
            n_fit_domains=2,
            test_id="bio_skip",
            test_domain="cell_bio",
            layer=12,
            rank=4,
            n_fit=8,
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
            skipped_reason="thin_target_gap",
        ),
    ]
    summary = cross_domain_transfer_summary(rows)
    assert len(summary) == 1
    assert summary[0].n_total == 3
    assert summary[0].n_eligible == 2
    assert abs(summary[0].mean_transfer_nt - 0.7) < 1e-9
    assert abs(summary[0].mean_random_nt_gap - 0.55) < 1e-9
    assert abs(summary[0].mean_empirical_nt_gap - 0.35) < 1e-9


def test_shared_local_decomposition_captures_common_direction():
    deltas = [
        torch.tensor([2.0, 0.1, 0.0]),
        torch.tensor([2.0, -0.1, 0.0]),
        torch.tensor([2.0, 0.0, 0.1]),
    ]
    result = shared_local_decomposition_from_deltas(deltas, layer=4, shared_rank=1)
    assert result.layer == 4
    assert result.shared_rank == 1
    assert result.shared_energy_fraction > 0.99
    assert result.local_energy_fraction < 0.01


def test_layer_profiles_and_distances_use_full_distribution():
    left = [
        PatchResult("hook_resid_post_den", 0, 0.0, 0.0, 0.0, 1.0, 1.0),
        PatchResult("hook_resid_post_den", 1, 0.0, 0.0, 0.0, 3.0, 3.0),
        PatchResult("hook_resid_post_den", 2, 0.0, 0.0, 0.0, -1.0, -1.0),
    ]
    right = [
        PatchResult("hook_resid_post_den", 0, 0.0, 0.0, 0.0, 0.0, 0.0),
        PatchResult("hook_resid_post_den", 1, 0.0, 0.0, 0.0, 0.0, 0.0),
        PatchResult("hook_resid_post_den", 2, 0.0, 0.0, 0.0, 4.0, 4.0),
    ]
    profile = layer_profile_from_results("left", left, n_layers=3)
    dist = layer_profile_distance("left", left, "right", right, n_layers=3)

    assert profile.peak_layer == 1
    assert profile.top3_mass == 1.0
    assert profile.effective_layers > 1.0
    assert dist.earth_mover > 0.0
    assert dist.symmetric_kl > 0.0
