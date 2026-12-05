"""Ship a release bundle to a Hugging Face Docker Space and verify it is serving.

Bundle = app/ + models/ (model.cbm, location_lookup.json, serving_meta.json) +
requirements-serve.txt + Dockerfile + Space README + version.txt (git SHA).
After upload the script waits for /health to report the exact version, then runs
smoke tests: one valid prediction (200) and one contract violation (422).

  uv run python scripts/deploy_space.py --repo USER/SPACE --url https://USER-SPACE.hf.space
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import httpx
from huggingface_hub import HfApi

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


def build_bundle(target: Path, version: str) -> None:
    shutil.copytree("app", target / "app", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (target / "models").mkdir()
    for name in MODEL_FILES:
        shutil.copy(Path("models") / name, target / "models" / name)
    shutil.copy("deploy/requirements-serve.txt", target / "requirements-serve.txt")
    shutil.copy("deploy/Dockerfile.hf", target / "Dockerfile")
    shutil.copy("deploy/space_README.md", target / "README.md")
    (target / "version.txt").write_text(version + "\n")


def wait_healthy(client: httpx.Client, url: str, version: str, minutes: int) -> None:
    deadline = time.time() + minutes * 60
    while time.time() < deadline:
        try:
            body = client.get(url + "/health").json()
            if body.get("status") == "healthy" and body.get("model_version") == version:
                print(f"healthy at {version}")
                return
            print(f"waiting... live version={body.get('model_version')}")
        except (httpx.HTTPError, ValueError):
            print("waiting... (building / waking)")
        time.sleep(15)
    raise SystemExit(f"Release {version} never became healthy at {url}")


def smoke(client: httpx.Client, url: str, version: str) -> None:
    headers = {"X-API-Key": os.getenv("PREDICT_API_KEY", "")}
    r = client.post(url + "/predict", json=SAMPLE, headers=headers)
    r.raise_for_status()
    body = r.json()
    assert body["model_version"] == version, body
    assert body["predicted_price_lkr"] > 0, body
    bad = client.post(url + "/predict", json={**SAMPLE, "house_sqft": -1}, headers=headers)
    assert bad.status_code == 422, bad.status_code
    print(f"smoke OK: predicted Rs. {body['predicted_price_lkr']:,.0f}; invalid input -> 422")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=os.getenv("HF_SPACE_REPO"))
    parser.add_argument("--url", default=os.getenv("HF_SPACE_URL"))
    parser.add_argument("--wait-minutes", type=int, default=20)
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()
    if not (args.repo and args.url):
        raise SystemExit("Provide --repo and --url (or HF_SPACE_REPO / HF_SPACE_URL)")

    version = git_sha()
    digest = hashlib.sha256(Path("models/model.cbm").read_bytes()).hexdigest()
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(args.repo, repo_type="space", space_sdk="docker", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        build_bundle(Path(tmp), version)
        commit = api.upload_folder(
            repo_id=args.repo,
            repo_type="space",
            folder_path=tmp,
            commit_message=f"Release {version}",
            delete_patterns=["app/**", "models/**"],
        )
    print(f"Space commit {commit.oid}; model sha256 {digest}")

    if args.skip_smoke:
        return
    url = args.url.rstrip("/")
    with httpx.Client(timeout=30) as client:
        wait_healthy(client, url, version, args.wait_minutes)
        smoke(client, url, version)


if __name__ == "__main__":
    main()
