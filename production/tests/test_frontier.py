import torch

from pearlygates.frontier import (
    contrast_basis_rows,
    default_layer_bands,
    layer_profile_distance,
    layer_profile_from_results,
    pairwise_abs_cosines,
    random_row_orthonormal_basis,
    shared_local_decomposition_from_deltas,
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
