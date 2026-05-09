import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

SCRIPTS = {
    "ae": os.path.join(ROOT, "tools", "class-sequential-train-with-buffer-ae.py"),
    "ae_hdc": os.path.join(ROOT, "tools", "class-sequential-train-with-buffer-ae-hdc.py"),
    "buffer": os.path.join(ROOT, "tools", "class-sequential-train-with-buffer.py"),
    "plain": os.path.join(ROOT, "tools", "class-sequential-train.py"),
}


@pytest.mark.parametrize("name,path", list(SCRIPTS.items()))
def test_help_runs(name, path):
    if not os.path.exists(path):
        pytest.skip("{} missing".format(path))
    res = subprocess.run(
        [sys.executable, path, "--help"],
        capture_output=True, text=True, cwd=ROOT, timeout=60,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize("path", [SCRIPTS["ae"], SCRIPTS["ae_hdc"]])
def test_help_lists_ae_args(path):
    if not os.path.exists(path):
        pytest.skip("{} missing".format(path))
    res = subprocess.run(
        [sys.executable, path, "--help"],
        capture_output=True, text=True, cwd=ROOT, timeout=60,
    )
    out = res.stdout
    for flag in ("--cnn", "--ae", "--dataset", "--checkpoint", "--ae-weights"):
        assert flag in out


def test_hdc_script_lists_bundle_k():
    res = subprocess.run(
        [sys.executable, SCRIPTS["ae_hdc"], "--help"],
        capture_output=True, text=True, cwd=ROOT, timeout=60,
    )
    assert "--bundle-k" in res.stdout
    assert "--warmup-epochs" in res.stdout


def test_missing_required_args_fails():
    res = subprocess.run(
        [sys.executable, SCRIPTS["ae"]],
        capture_output=True, text=True, cwd=ROOT, timeout=60,
    )
    assert res.returncode != 0
