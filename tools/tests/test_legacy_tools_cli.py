import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOLS = os.path.join(ROOT, "tools")

LEGACY_HELP_OK = [
    "train_cnn.py",
    "inference_cnn.py",
]


@pytest.mark.parametrize("name", LEGACY_HELP_OK)
def test_legacy_script_help(name):
    path = os.path.join(TOOLS, name)
    if not os.path.exists(path):
        pytest.skip("{} missing".format(name))
    res = subprocess.run(
        [sys.executable, path, "--help"],
        capture_output=True, text=True, cwd=ROOT, timeout=60,
    )
    assert res.returncode == 0, "{}: {}".format(name, res.stderr)


def test_get_model_info_help():
    path = os.path.join(TOOLS, "get_model_info.py")
    if not os.path.exists(path):
        pytest.skip("get_model_info.py missing")
    res = subprocess.run(
        [sys.executable, path, "--help"],
        capture_output=True, text=True, cwd=ROOT, timeout=60,
    )
    assert res.returncode == 0, res.stderr
    assert "--model" in res.stdout or "-m" in res.stdout
