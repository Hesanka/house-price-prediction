"""Fail unless the production model (HF model repo `main`) is the checked-out git commit.

The public Streamlit app always serves the release on `main` of HF_MODEL_REPO (it re-checks
every 5 minutes), so this is the production-version check used by CD and the Monitor workflow.
"""

import json
import os
import subprocess

from huggingface_hub import hf_hub_download

expected = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
repo = os.environ["HF_MODEL_REPO"]
release = json.loads(open(hf_hub_download(repo, "release.json", force_download=True)).read())
print(release)
if release.get("version") != expected:
    raise SystemExit(f"Production model is {release.get('version')}, expected {expected}; stop.")
print(f"production model is {expected[:8]}")
