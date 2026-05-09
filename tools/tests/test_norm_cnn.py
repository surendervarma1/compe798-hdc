import torch
from torch import nn

from _buffer_impls import NormCNN


class IdentityClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3 * 4 * 4, 5)

    def forward(self, x):
        return self.fc(x.view(x.size(0), -1))


def test_norm_cnn_applies_normalization():
    base = IdentityClassifier()
    seen = {}

    def nfn(x):
        seen["called"] = True
        return x * 2.0

    wrapped = NormCNN(base, nfn)
    x = torch.zeros(2, 3, 4, 4)
    out = wrapped(x)
    assert seen.get("called") is True
    assert out.shape == (2, 5)


def test_norm_cnn_identity_passthrough():
    base = IdentityClassifier()
    wrapped = NormCNN(base, lambda x: x)
    x = torch.randn(1, 3, 4, 4)
    out_a = wrapped(x)
    out_b = base(x)
    assert torch.allclose(out_a, out_b)


def test_norm_cnn_grad_flow():
    base = IdentityClassifier()
    wrapped = NormCNN(base, lambda x: (x - 0.5) / 0.25)
    x = torch.randn(2, 3, 4, 4, requires_grad=True)
    out = wrapped(x).sum()
    out.backward()
    assert x.grad is not None
    assert x.grad.abs().sum().item() > 0
