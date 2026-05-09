import math

import torch
import torch.nn.functional as F

from _buffer_impls import (
    HDCReplayBuffer, TinyAE, make_loader,
    build_hadamard_keys, hdc_unbind, kronecker_hadamard,
)


def _data(n, in_ch=1, img=32):
    torch.manual_seed(0)
    return torch.rand(n, in_ch, img, img)


def test_kronecker_row_is_pm_one():
    row = kronecker_hadamard(64, 5, torch.device("cpu"))
    assert torch.all((row == 1) | (row == -1))


def test_keys_orthogonal():
    dim = 64
    keys = build_hadamard_keys(dim, dim, torch.device("cpu"))
    gram = keys @ keys.t()
    assert torch.allclose(gram, dim * torch.eye(dim))


def test_empty_hdc_buffer():
    keys = build_hadamard_keys(16, 2, torch.device("cpu"))
    buf = HDCReplayBuffer(latent_dim=16, K=2, hdc_keys=keys)
    assert len(buf) == 0
    assert buf.unique_classes() == []
    x, y = buf.sample_balanced_decoded(TinyAE(latent_dim=16), 4, torch.device("cpu"))
    assert x is None and y is None


def test_add_class_creates_correct_bundle_count():
    keys = build_hadamard_keys(16, 2, torch.device("cpu"))
    buf = HDCReplayBuffer(latent_dim=16, K=2, hdc_keys=keys)
    images = _data(20)
    loader = make_loader(images, torch.zeros(20, dtype=torch.long), 8)
    buf.add_class(TinyAE(latent_dim=16), loader, label=0, n_samples=20, dev=torch.device("cpu"))
    assert len(buf) == 10
    assert buf.bundles.shape == (10, 16)
    assert buf.norms.shape == (10, 2)


def test_unique_classes_sorted():
    keys = build_hadamard_keys(16, 2, torch.device("cpu"))
    buf = HDCReplayBuffer(latent_dim=16, K=2, hdc_keys=keys)
    ae = TinyAE(latent_dim=16)
    for cls in [3, 1, 2, 0]:
        loader = make_loader(_data(8), torch.full((8,), cls, dtype=torch.long), 4)
        buf.add_class(ae, loader, cls, 8, torch.device("cpu"))
    assert buf.unique_classes() == [0, 1, 2, 3]


def test_sampled_decoded_shape_and_balance():
    keys = build_hadamard_keys(16, 2, torch.device("cpu"))
    buf = HDCReplayBuffer(latent_dim=16, K=2, hdc_keys=keys)
    ae = TinyAE(latent_dim=16)
    for cls in range(3):
        loader = make_loader(_data(10), torch.full((10,), cls, dtype=torch.long), 4)
        buf.add_class(ae, loader, cls, 10, torch.device("cpu"))
    x, y = buf.sample_balanced_decoded(ae, 9, torch.device("cpu"))
    assert x.shape[0] == y.shape[0]
    assert x.shape[1:] == (1, 32, 32)
    counts = torch.bincount(y, minlength=3)
    assert counts.min().item() >= 1


def test_unbind_recovers_with_expected_cosine():
    dim = 64
    K = 4
    keys = build_hadamard_keys(dim, K, torch.device("cpu"))
    torch.manual_seed(0)
    cos_scores = []
    for _ in range(40):
        vecs = torch.randn(K, dim)
        norms = vecs.norm(dim=1, keepdim=True).clamp(min=1e-8)
        normed = vecs / norms
        bundle = (normed * keys).sum(dim=0) / float(K)
        for i in range(K):
            recovered = hdc_unbind(bundle, keys[i], norms[i].item(), K)
            cos_scores.append(F.cosine_similarity(
                vecs[i].unsqueeze(0), recovered.unsqueeze(0)).item())
    avg = sum(cos_scores) / len(cos_scores)
    assert abs(avg - 1.0 / math.sqrt(K)) < 0.1


def test_partial_group_is_dropped():
    keys = build_hadamard_keys(16, 4, torch.device("cpu"))
    buf = HDCReplayBuffer(latent_dim=16, K=4, hdc_keys=keys)
    ae = TinyAE(latent_dim=16)
    loader = make_loader(_data(7), torch.zeros(7, dtype=torch.long), 8)
    buf.add_class(ae, loader, 0, 7, torch.device("cpu"))
    assert len(buf) == 1
