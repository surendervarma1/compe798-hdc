import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOLS = os.path.join(ROOT, "tools")

SCRIPTS = [
    "test_hdc_binding.py",
    "test_hdc_bundling.py",
    "test_hdc_unbinding.py",
]


@pytest.mark.parametrize("name", SCRIPTS)
def test_standalone_script_runs_and_passes(name):
    path = os.path.join(TOOLS, name)
    res = subprocess.run(
        [sys.executable, path],
        capture_output=True, text=True, cwd=ROOT, timeout=120,
    )
    assert res.returncode == 0, res.stderr
    assert "FAIL" not in res.stdout
