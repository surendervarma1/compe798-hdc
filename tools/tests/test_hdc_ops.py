import math
import sys
import os

import pytest
import torch
import torch.nn.functional as F

TOOLS = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import test_hdc_binding as hdc_bind_mod
import test_hdc_bundling as hdc_bundle_mod
import test_hdc_unbinding as hdc_unbind_mod


@pytest.mark.parametrize("dim", [2, 4, 8, 16, 64, 256, 1024])
def test_hadamard_row_length(dim):
    row = hdc_bind_mod.kronecker_hadamard(dim, 0)
    assert row.shape == (dim,)


@pytest.mark.parametrize("dim", [4, 16, 64, 256])
def test_hadamard_values_are_pm_one(dim):
    for idx in range(dim):
        row = hdc_bind_mod.kronecker_hadamard(dim, idx)
        assert torch.all((row == 1) | (row == -1))


@pytest.mark.parametrize("dim", [4, 8, 16, 64])
def test_hadamard_rows_orthogonal(dim):
    rows = torch.stack([hdc_bind_mod.kronecker_hadamard(dim, i) for i in range(dim)])
    gram = rows @ rows.t()
    assert torch.allclose(gram, dim * torch.eye(dim))


@pytest.mark.parametrize("dim", [16, 64, 256, 1024])
def test_bind_unbind_round_trip(dim):
    torch.manual_seed(0)
    for key_idx in range(min(4, dim)):
        v = torch.randn(dim)
        k = hdc_bind_mod.kronecker_hadamard(dim, key_idx)
        recovered = hdc_bind_mod.unbind(hdc_bind_mod.bind(v, k), k)
        assert torch.allclose(recovered, v, atol=1e-6)
        assert F.mse_loss(recovered, v).item() < 1e-10


@pytest.mark.parametrize("K", [1, 2, 3, 5, 10, 20])
def test_bundling_cosine_follows_inverse_sqrt_k(K):
    torch.manual_seed(123)
    dim = 256
    keys = hdc_bundle_mod.build_keys(dim, K)
    cos_scores = []
    for _ in range(60):
        vecs = torch.randn(K, dim)
        m = hdc_bundle_mod.bundle(vecs, keys)
        for i in range(K):
            recovered = m * keys[i]
            cos = F.cosine_similarity(
                vecs[i].unsqueeze(0), recovered.unsqueeze(0)).item()
            cos_scores.append(cos)
    avg = sum(cos_scores) / len(cos_scores)
    expected = 1.0 / math.sqrt(K)
    assert abs(avg - expected) < 0.07


@pytest.mark.parametrize("K", [2, 3, 5, 10])
def test_normalized_unbinding_matches_theory(K):
    torch.manual_seed(7)
    dim = 256
    keys = hdc_unbind_mod.build_keys(dim, K)
    cos_scores = []
    for _ in range(50):
        vecs = torch.randn(K, dim) * (1.0 + torch.rand(K, 1))
        rec = hdc_unbind_mod.bundle_and_unbind_normalized(vecs, keys, K)
        for i in range(K):
            cos_scores.append(F.cosine_similarity(
                vecs[i].unsqueeze(0), rec[i].unsqueeze(0)).item())
    avg = sum(cos_scores) / len(cos_scores)
    expected = 1.0 / math.sqrt(K)
    assert abs(avg - expected) < 0.1


def test_normalized_unbinding_returns_correct_shape():
    torch.manual_seed(1)
    dim = 64
    K = 3
    keys = hdc_unbind_mod.build_keys(dim, K)
    vecs = torch.randn(K, dim) * 5.0
    rec = hdc_unbind_mod.bundle_and_unbind_normalized(vecs, keys, K)
    assert rec.shape == vecs.shape


def test_normalized_unbinding_signal_correlated_with_input():
    torch.manual_seed(2)
    dim = 256
    K = 4
    keys = hdc_unbind_mod.build_keys(dim, K)
    vecs = torch.randn(K, dim)
    rec = hdc_unbind_mod.bundle_and_unbind_normalized(vecs, keys, K)
    for i in range(K):
        cos_self = F.cosine_similarity(vecs[i].unsqueeze(0), rec[i].unsqueeze(0)).item()
        for j in range(K):
            if j == i:
                continue
            cos_other = F.cosine_similarity(vecs[j].unsqueeze(0), rec[i].unsqueeze(0)).item()
            assert cos_self > cos_other


def test_ssim_self_is_close_to_one():
    torch.manual_seed(0)
    v = torch.randn(128)
    s = hdc_unbind_mod.ssim_1d(v, v)
    assert abs(s - 1.0) < 0.05


def test_ssim_unrelated_is_low():
    torch.manual_seed(0)
    a = torch.randn(128)
    b = torch.randn(128)
    s = hdc_unbind_mod.ssim_1d(a, b)
    assert s < 0.5
