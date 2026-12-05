"""MLflow model registry helpers (DagsHub). Champion = model version with alias @champion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src import tracking
from src.config import load_params, path


def names() -> tuple[str, str]:
    reg = load_params()["registry"]
    return reg["model_name"], reg["alias"]


def champion_version():
    """Return the champion ModelVersion, or None if the registry has no champion yet."""
    name, alias = names()
    client = MlflowClient()
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException as err:
        if err.error_code in {"RESOURCE_DOES_NOT_EXIST", "NOT_FOUND", "INVALID_PARAMETER_VALUE"}:
            return None
        raise


def download_champion(dst: Path) -> Path | None:
    version = champion_version()
    if version is None:
        return None
    local = mlflow.artifacts.download_artifacts(
        artifact_uri=f"runs:/{version.run_id}/model/model.cbm", dst_path=str(dst)
    )
    return Path(local)


def promote() -> None:
    """Register the model from reports/run_info.json and point @champion at it."""
    name, alias = names()
    run_id = json.loads(path("reports/run_info.json").read_text())["run_id"]
    client = MlflowClient()
    try:
        client.create_registered_model(name)
    except MlflowException:
        pass  # already exists
    source = f"{client.get_run(run_id).info.artifact_uri}/model"
    version = client.create_model_version(name, source=source, run_id=run_id)
    client.set_registered_model_alias(name, alias, version.version)
    client.set_model_version_tag(name, version.version, "git_sha", tracking.git_sha())
    print(f"{name} v{version.version} (run {run_id}) is now @{alias}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["promote", "show"])
    args = parser.parse_args()
    tracking.configure()
    if args.command == "promote":
        promote()
    else:
        v = champion_version()
        print("no champion" if v is None else f"champion v{v.version} run={v.run_id}")


if __name__ == "__main__":
    main()
