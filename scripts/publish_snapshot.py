"""Write a release or monitoring snapshot to Neon Postgres (read by the Vercel dashboard).

  release : reports/eval_metrics.json + run_info.json + shap_importance.json + hashes
  monitor : monitoring/drift_summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb


def sha256(p: str) -> str | None:
    f = Path(p)
    return hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["release", "monitor"])
    args = parser.parse_args()
    version = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    if args.kind == "release":
        payload = json.loads(Path("reports/eval_metrics.json").read_text())
        payload["run_info"] = json.loads(Path("reports/run_info.json").read_text())
        payload["shap"] = json.loads(Path("reports/shap_importance.json").read_text())
        gate = Path("reports/gate_result.json")
        if gate.exists():
            payload["gate"] = json.loads(gate.read_text())
        payload["model_sha256"] = sha256("models/model.cbm")
        payload["dvc_lock_sha256"] = sha256("dvc.lock")
    else:
        payload = json.loads(Path("monitoring/drift_summary.json").read_text())

    server = os.getenv("GITHUB_SERVER_URL", "https://github.com")
    repo, run = os.getenv("GITHUB_REPOSITORY"), os.getenv("GITHUB_RUN_ID")
    if repo and run:
        payload["workflow_url"] = f"{server}/{repo}/actions/runs/{run}"

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute(
            "INSERT INTO snapshots(kind, model_version, payload) VALUES (%s, %s, %s)",
            (args.kind, version, Jsonb(payload)),
        )
    print(f"{args.kind} snapshot published for {version[:8]}")


if __name__ == "__main__":
    main()
