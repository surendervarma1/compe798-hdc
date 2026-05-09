import csv
import importlib
import os
import sys

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOLS = os.path.join(ROOT, "tools")
for p in (ROOT, TOOLS):
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.fixture
def gp(monkeypatch, tmp_path):
    ckpt = tmp_path / "checkpoints"
    out = tmp_path / "plots"
    ckpt.mkdir()
    out.mkdir()
    monkeypatch.chdir(tmp_path)
    if "generate_plots" in sys.modules:
        del sys.modules["generate_plots"]
    mod = importlib.import_module("generate_plots")
    mod.CKPT_DIR = str(ckpt)
    mod.OUT_DIR = str(out)
    return mod, str(ckpt), str(out)


def _write_ckpt(path, train, valid, test, latent=1024):
    torch.save({
        "train_accuracy": train,
        "valid_accuracy": valid,
        "test_accuracy": test,
        "latent_dim": latent,
    }, path)


def test_load_results_empty(gp):
    mod, _, _ = gp
    res = mod.load_results()
    assert isinstance(res, dict)
    for ds in mod.DATASETS:
        assert res[ds] == {}


def test_load_results_picks_up_files(gp):
    mod, ckpt, _ = gp
    _write_ckpt(os.path.join(ckpt, "sweep_mnist_buf50_k1.pth"), 95, 94, 93)
    _write_ckpt(os.path.join(ckpt, "sweep_mnist_buf200_k2.pth"), 96, 95, 94)
    res = mod.load_results()
    assert (50, 1) in res["mnist"]
    assert (200, 2) in res["mnist"]
    assert res["mnist"][(50, 1)]["test"] == 93.0
    assert res["mnist"][(200, 2)]["latent_dim"] == 1024


def test_export_results_table_writes_csv(gp):
    mod, ckpt, out = gp
    _write_ckpt(os.path.join(ckpt, "sweep_cifar10_buf50_k1.pth"), 70, 65, 60)
    res = mod.load_results()
    mod.export_results_table(res)
    csv_path = os.path.join(out, "sweep_results.csv")
    assert os.path.exists(csv_path)
    with open(csv_path) as f:
        rows = list(csv.reader(f))
    assert rows[0][0] == "Dataset"
    assert any(r[0] == "CIFAR10" for r in rows[1:])


def test_plot_accuracy_vs_buffer_creates_png(gp):
    mod, ckpt, out = gp
    _write_ckpt(os.path.join(ckpt, "sweep_mnist_buf50_k1.pth"), 95, 94, 93)
    _write_ckpt(os.path.join(ckpt, "sweep_mnist_buf200_k1.pth"), 96, 95, 94)
    res = mod.load_results()
    mod.plot_accuracy_vs_buffer(res, "mnist")
    assert os.path.exists(os.path.join(out, "accuracy_vs_buffer_mnist.png"))


def test_plot_accuracy_vs_k_creates_png(gp):
    mod, ckpt, out = gp
    _write_ckpt(os.path.join(ckpt, "sweep_cifar10_buf50_k1.pth"), 70, 65, 60)
    _write_ckpt(os.path.join(ckpt, "sweep_cifar10_buf50_k2.pth"), 71, 66, 61)
    res = mod.load_results()
    mod.plot_accuracy_vs_k(res, "cifar10")
    assert os.path.exists(os.path.join(out, "accuracy_vs_k_cifar10.png"))


def test_plot_memory_vs_accuracy_creates_png(gp):
    mod, ckpt, out = gp
    _write_ckpt(os.path.join(ckpt, "sweep_cifar100_buf200_k1.pth"), 50, 45, 40)
    _write_ckpt(os.path.join(ckpt, "sweep_cifar100_buf500_k1.pth"), 55, 50, 45)
    res = mod.load_results()
    mod.plot_memory_vs_accuracy(res, "cifar100")
    assert os.path.exists(os.path.join(out, "memory_vs_accuracy_cifar100.png"))


def test_plot_combined_comparison_creates_png(gp):
    mod, ckpt, out = gp
    _write_ckpt(os.path.join(ckpt, "sweep_mnist_buf50_k1.pth"), 95, 94, 93)
    _write_ckpt(os.path.join(ckpt, "sweep_cifar10_buf50_k1.pth"), 70, 65, 60)
    _write_ckpt(os.path.join(ckpt, "sweep_cifar100_buf200_k1.pth"), 50, 45, 40)
    res = mod.load_results()
    mod.plot_combined_comparison(res)
    assert os.path.exists(os.path.join(out, "combined_comparison.png"))
