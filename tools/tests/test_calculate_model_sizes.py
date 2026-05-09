import os
import sys

import pytest
import torch
from torch import nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOLS = os.path.join(ROOT, "tools")
for p in (ROOT, TOOLS):
    if p not in sys.path:
        sys.path.insert(0, p)

import calculate_model_sizes as cms


class TwoLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 8)
        self.b = nn.Linear(8, 2)


def test_count_params_matches_manual():
    m = TwoLinear()
    total, trainable = cms.count_params(m)
    expected = (4 * 8 + 8) + (8 * 2 + 2)
    assert total == expected
    assert trainable == expected


def test_size_mb_default_is_float32():
    n = 1024 * 1024
    assert pytest.approx(cms.size_mb(n), rel=1e-9) == 4.0


def test_size_mb_custom_dtype():
    n = 1024 * 1024
    assert pytest.approx(cms.size_mb(n, dtype_bytes=2), rel=1e-9) == 2.0


def test_count_params_skips_frozen():
    m = TwoLinear()
    for p in m.a.parameters():
        p.requires_grad = False
    total, trainable = cms.count_params(m)
    frozen = 4 * 8 + 8
    assert total == (4 * 8 + 8) + (8 * 2 + 2)
    assert trainable == total - frozen


def test_main_runs_without_error(capsys):
    cms.main()
    out = capsys.readouterr().out
    assert "Model size report" in out
    assert "ConvAE" in out
