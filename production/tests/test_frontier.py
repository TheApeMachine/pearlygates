import torch

from pearlygates.frontier import contrast_basis_rows, pairwise_abs_cosines, random_row_orthonormal_basis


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
