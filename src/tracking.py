"""MLflow tracking: DagsHub when credentials exist, otherwise a local sqlite store (mlflow.db)."""

from __future__ import annotations

import os
import subprocess

import mlflow

EXPERIMENT = "western-house-price"


def configure(experiment: str = EXPERIMENT) -> str:
    owner, repo, token = (os.getenv(k) for k in ("DAGSHUB_OWNER", "DAGSHUB_REPO", "DAGSHUB_TOKEN"))
    if owner and repo and token:
        os.environ.setdefault("MLFLOW_TRACKING_USERNAME", owner)
        os.environ.setdefault("MLFLOW_TRACKING_PASSWORD", token)
        uri = f"https://dagshub.com/{owner}/{repo}.mlflow"
    else:
        uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    return uri


def is_remote() -> bool:
    return mlflow.get_tracking_uri().startswith("http")


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"
