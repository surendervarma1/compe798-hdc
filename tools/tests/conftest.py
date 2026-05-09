import os
import sys

HERE = os.path.dirname(__file__)
TOOLS_DIR = os.path.abspath(os.path.join(HERE, ".."))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

for p in (REPO_ROOT, TOOLS_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
