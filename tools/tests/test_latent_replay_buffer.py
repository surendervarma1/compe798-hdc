import torch

from _buffer_impls import LatentReplayBuffer, TinyAE, make_loader


def _make_data(n, in_ch=1, img=32):
    torch.manual_seed(0)
    return torch.rand(n, in_ch, img, img)


def test_empty_buffer_state():
    buf = LatentReplayBuffer(latent_dim=16)
    assert len(buf) == 0
    assert buf.unique_classes() == []
    x, y = buf.sample_balanced_decoded(TinyAE(latent_dim=16), 8, torch.device("cpu"))
    assert x is None and y is None


def test_add_class_grows_buffer():
    ae = TinyAE(latent_dim=16)
    buf = LatentReplayBuffer(latent_dim=16)
    images = _make_data(20)
    labels = torch.zeros(20, dtype=torch.long)
    loader = make_loader(images, labels, batch_size=8)
    taken = buf.add_class(ae, loader, label=0, n_samples=20, dev=torch.device("cpu"))
    assert taken == 20
    assert len(buf) == 20
    assert buf.unique_classes() == [0]


def test_add_class_caps_at_n_samples():
    ae = TinyAE(latent_dim=16)
    buf = LatentReplayBuffer(latent_dim=16)
    images = _make_data(50)
    labels = torch.zeros(50, dtype=torch.long)
    loader = make_loader(images, labels, batch_size=8)
    taken = buf.add_class(ae, loader, label=0, n_samples=10, dev=torch.device("cpu"))
    assert taken == 10
    assert len(buf) == 10


def test_add_multiple_classes():
    ae = TinyAE(latent_dim=16)
    buf = LatentReplayBuffer(latent_dim=16)
    for cls in range(3):
        images = _make_data(12)
        labels = torch.full((12,), cls, dtype=torch.long)
        loader = make_loader(images, labels, batch_size=4)
        buf.add_class(ae, loader, label=cls, n_samples=12, dev=torch.device("cpu"))
    assert len(buf) == 36
    assert buf.unique_classes() == [0, 1, 2]


def test_sample_balanced_decoded_shape_and_balance():
    ae = TinyAE(latent_dim=16)
    buf = LatentReplayBuffer(latent_dim=16)
    for cls in range(4):
        images = _make_data(20)
        labels = torch.full((20,), cls, dtype=torch.long)
        loader = make_loader(images, labels, batch_size=8)
        buf.add_class(ae, loader, label=cls, n_samples=20, dev=torch.device("cpu"))
    x, y = buf.sample_balanced_decoded(ae, 16, torch.device("cpu"))
    assert x.shape[0] == y.shape[0]
    assert x.shape[1:] == (1, 32, 32)
    counts = torch.bincount(y, minlength=4)
    assert counts.min().item() >= 1


def test_decoded_values_clamped_to_unit():
    ae = TinyAE(latent_dim=16)
    buf = LatentReplayBuffer(latent_dim=16)
    images = _make_data(8)
    labels = torch.zeros(8, dtype=torch.long)
    buf.add_class(ae, make_loader(images, labels, 4), 0, 8, torch.device("cpu"))
    x, _ = buf.sample_balanced_decoded(ae, 4, torch.device("cpu"))
    assert x.min().item() >= 0.0
    assert x.max().item() <= 1.0


def test_storage_dtype_is_float16():
    ae = TinyAE(latent_dim=16)
    buf = LatentReplayBuffer(latent_dim=16)
    buf.add_class(ae, make_loader(_make_data(8), torch.zeros(8, dtype=torch.long), 4),
                  0, 8, torch.device("cpu"))
    assert buf.data.dtype == torch.float16
