"""Get the released model from the Hugging Face model repo (HF_MODEL_REPO).

`scripts/deploy.py` publishes each release to the repo's `main` branch and tags it with the git
SHA. `main` is therefore always the current production model, and `release.json` in the repo says
which git commit it came from. The Streamlit app, the replayer and the local Docker image all
load the model through this module, so they serve exactly the published artifact.

  python -m app.fetch_model          # download into models/ (no-op when models/ is present)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from app.predictor import Predictor, read_version

ROOT = Path(os.getenv("APP_ROOT", Path(__file__).resolve().parents[1]))
MODEL_FILES = ("model.cbm", "location_lookup.json", "serving_meta.json", "release.json")


def latest_revision(repo: str) -> str:
    """Commit id of `main` in the model repo (changes on every release)."""
    return HfApi().model_info(repo).sha


def download(repo: str, revision: str, target: Path) -> Path:
    for name in MODEL_FILES:
        hf_hub_download(repo, name, revision=revision, local_dir=target)
    return target


def load_predictor(repo: str | None = None, revision: str = "main") -> Predictor:
    """Predictor for the published release (or the local models/ folder when repo is None)."""
    if not repo:
        return Predictor()
    target = download(repo, revision, ROOT / ".model_cache" / revision)
    p = Predictor(target)
    release = json.loads((target / "release.json").read_text())
    p.version = release["version"]
    return p


def main() -> None:
    target = ROOT / "models"
    repo = os.getenv("HF_MODEL_REPO")
    if (target / "model.cbm").exists() and not os.getenv("FORCE_MODEL_DOWNLOAD"):
        print(f"models/ already present (version {read_version()}); skipping download")
        return
    if not repo:
        raise SystemExit("models/ is empty and HF_MODEL_REPO is not set")
    download(repo, os.getenv("MODEL_REVISION", "main"), target)
    version = json.loads((target / "release.json").read_text())["version"]
    (target / "version.txt").write_text(version + "\n")
    print(f"downloaded model {version[:8]} from {repo}")


if __name__ == "__main__":
    main()
