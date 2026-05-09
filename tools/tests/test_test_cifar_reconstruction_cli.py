import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPT = os.path.join(ROOT, "tools", "test_cifar_reconstruction.py")


def _run(args):
    return subprocess.run(
        [sys.executable, SCRIPT] + args,
        capture_output=True, text=True, cwd=ROOT, timeout=60,
    )


def test_help_runs():
    res = _run(["--help"])
    assert res.returncode == 0, res.stderr
    for flag in ("--ae-weights", "--bundle-k", "--n-images", "--output", "--dataset"):
        assert flag in res.stdout


def test_missing_ae_weights_fails():
    res = _run([])
    assert res.returncode != 0
