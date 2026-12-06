"""Release: publish the model to the Hugging Face model repo and smoke-test the published artifact.

1. Upload models/ (model.cbm, location_lookup.json, serving_meta.json) + release.json (git SHA,
   metrics) + a model card to HF_MODEL_REPO `main`, and tag that commit with the git SHA.
2. Download the release back from the tag (exactly what the app will load), then smoke-test it:
   one valid prediction must succeed and report this version, one contract violation must be
   rejected.

The public Streamlit app checks the model repo every 5 minutes, so it serves the new release
without a redeploy; `scripts/check_live.py` confirms which release is live.

  uv run python scripts/deploy.py --model-repo USER/western-house-price-model
Env fallbacks: HF_MODEL_REPO, HF_TOKEN.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.fetch_model import load_predictor  # noqa: E402
from app.schemas import HouseFeatures  # noqa: E402

SAMPLE = {
    "district": "colombo",
    "sub_location": "maharagama",
    "house_sqft": 1800,
    "land_perches": 10,
    "bedrooms": 3,
    "bathrooms": 2,
    "storeys": 2,
}
MODEL_FILES = ("model.cbm", "location_lookup.json", "serving_meta.json")


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def require_pushed(sha: str) -> None:
    """The release version must be a commit that exists on GitHub (CI checkouts always do)."""
    if os.getenv("GITHUB_ACTIONS"):
        return
    subprocess.run(["git", "fetch", "--quiet"], check=False)
    remote = subprocess.check_output(["git", "branch", "-r", "--contains", sha], text=True)
    if not remote.strip():
        raise SystemExit(f"Commit {sha[:8]} is not on GitHub yet: run `git push` first.")


def load_metrics() -> dict:
    f = Path("reports/eval_metrics.json")
    return json.loads(f.read_text()) if f.exists() else {}


def model_card(sha: str, digest: str, m: dict) -> str:
    def pct(key):
        x = m.get(key)
        return f"{100 * x:.1f}%" if isinstance(x, int | float) else "n/a"

    r2 = f"{m['r2_log']:.3f}" if "r2_log" in m else "n/a"
    return f"""---
library_name: catboost
tags: [tabular-regression, catboost, shap, real-estate, sri-lanka]
pipeline_tag: tabular-regression
---

# Western Province (Sri Lanka) house price model

CatBoost regressor that estimates asking prices of houses in Colombo, Gampaha and Kalutara
from ikman.lk listings. The target is log(price) deflated with the CBSL residential Land
Valuation Indicator, so predictions are re-inflated to the latest index at serving time.
Every prediction in the app is explained with exact TreeSHAP values.

| Metric | Value |
|---|---|
| MAPE, random hold-out (2022-23) | {pct("mape")} |
| Median APE, hold-out | {pct("median_ape")} |
| R² (log price), hold-out | {r2} |
| MAPE, out-of-time Nov 2025 - Jan 2026 | {pct("future_mape")} |
| MAPE, out-of-time Oct - Dec 2026 | {pct("recent_mape")} |

Files: `model.cbm` (CatBoost), `location_lookup.json` (sub-location coordinates and latest
LVI per district), `serving_meta.json` (80% error band), `release.json` (git commit and
metrics of this release). `main` is the production model; every release is also tagged with
the git commit of the code that produced it.

- Release: `{sha}`
- model.cbm sha256: `{digest}`
- Load: `CatBoostRegressor().load_model("model.cbm")`
"""


def publish(api: HfApi, repo: str, sha: str) -> str:
    """Upload the release; return the Hugging Face commit id it was published as."""
    digest = hashlib.sha256(Path("models/model.cbm").read_bytes()).hexdigest()
    metrics = load_metrics()
    release = {
        "version": sha,
        "published_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_sha256": digest,
        "metrics": {
            k: metrics.get(k)
            for k in ("mape", "median_ape", "r2_log", "future_mape", "recent_mape")
        },
    }
    api.create_repo(repo, repo_type="model", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name in MODEL_FILES:
            shutil.copy(Path("models") / name, Path(tmp) / name)
        (Path(tmp) / "release.json").write_text(json.dumps(release, indent=2))
        (Path(tmp) / "README.md").write_text(model_card(sha, digest, metrics), encoding="utf-8")
        commit = api.upload_folder(
            repo_id=repo, repo_type="model", folder_path=tmp, commit_message=f"Release {sha}"
        )
    # A 40-hex tag name is read by the Hub as a commit id and cannot be downloaded from, so the
    # tag gets a prefix; release.json still carries the full git SHA.
    tag = f"release-{sha[:12]}"
    api.create_tag(repo, tag=tag, revision=commit.oid, repo_type="model", exist_ok=True)
    print(f"published https://huggingface.co/{repo} (tag {tag}, sha256 {digest[:12]})")
    return commit.oid


def smoke(repo: str, sha: str, revision: str) -> None:
    p = load_predictor(repo, revision)
    assert p.version == sha, f"release.json says {p.version}, expected {sha}"
    result = p.predict(HouseFeatures(**SAMPLE))
    assert result["predicted_price_lkr"] > 0, result
    try:
        HouseFeatures(**{**SAMPLE, "house_sqft": -1})
    except ValidationError:
        pass
    else:
        raise AssertionError("invalid input was accepted")
    print(
        f"smoke OK on the published artifact: Rs. {result['predicted_price_lkr']:,.0f} "
        "for the sample house; invalid input rejected"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-repo", default=os.getenv("HF_MODEL_REPO"))
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()
    if not args.model_repo:
        raise SystemExit("Provide --model-repo (or HF_MODEL_REPO)")

    sha = git_sha()
    require_pushed(sha)
    revision = publish(HfApi(token=os.environ["HF_TOKEN"]), args.model_repo, sha)
    if not args.skip_smoke:
        smoke(args.model_repo, sha, revision)


if __name__ == "__main__":
    main()
