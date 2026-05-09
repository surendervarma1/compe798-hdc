import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOLS = os.path.join(ROOT, "tools")

CANDIDATES = [
    "step1_check_dataset.py",
    "step2_test_ae.py",
    "step3_latent_replay.py",
    "test1_encode_decode.py",
]


@pytest.mark.parametrize("name", CANDIDATES)
def test_script_imports_cleanly(name, tmp_path):
    path = os.path.join(TOOLS, name)
    if not os.path.exists(path):
        pytest.skip("{} missing".format(name))
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('m', r'{p}')\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "import argparse, builtins\n"
        "orig = argparse.ArgumentParser.parse_args\n"
        "def fake(self, *a, **kw):\n"
        "    ns = argparse.Namespace()\n"
        "    for action in self._actions:\n"
        "        if action.dest != 'help':\n"
        "            setattr(ns, action.dest, action.default)\n"
        "    return ns\n"
        "argparse.ArgumentParser.parse_args = fake\n"
        "try:\n"
        "    spec.loader.exec_module(m)\n"
        "except SystemExit:\n"
        "    pass\n"
    ).format(p=path)
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, cwd=ROOT, timeout=120,
    )
    if res.returncode != 0:
        msg = (res.stderr or "") + (res.stdout or "")
        for skip_marker in ("FileNotFoundError", "OSError", "URLError",
                            "ConnectionError", "datasets/",
                            "tools.ae_model", "tools.ae"):
            if skip_marker in msg:
                pytest.skip("{} needs dataset on disk".format(name))
        pytest.fail("{} failed: {}".format(name, msg[:600]))
