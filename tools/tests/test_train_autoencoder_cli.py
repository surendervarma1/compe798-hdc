import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPT = os.path.join(ROOT, "tools", "train_autoencoder.py")


def _help_text():
    res = subprocess.run(
        [sys.executable, SCRIPT, "--help"],
        capture_output=True, text=True, cwd=ROOT, timeout=60,
    )
    assert res.returncode == 0, res.stderr
    return res.stdout


def test_help_runs():
    assert "--model" in _help_text()


def test_help_lists_required_args():
    out = _help_text()
    for flag in ("--model", "--dataset", "--checkpoint"):
        assert flag in out


def test_help_lists_optional_args():
    out = _help_text()
    for flag in ("--epochs", "--batch-size", "--latent-dim", "--train-ratio"):
        assert flag in out


def test_missing_required_args_exits_nonzero():
    res = subprocess.run(
        [sys.executable, SCRIPT],
        capture_output=True, text=True, cwd=ROOT, timeout=60,
    )
    assert res.returncode != 0
