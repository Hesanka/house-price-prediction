"""Train the production CatBoost model and log it (with lineage) to MLflow on DagsHub."""

from __future__ import annotations

import hashlib
import json
import time

import mlflow
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src import tracking
from src.config import load_params, path
from src.data import FEATURES
from src.model import MODEL_PATH, catboost_params, pool


def file_sha256(p) -> str:
    return hashlib.sha256(path(str(p)).read_bytes()).hexdigest()


def main() -> None:
    params = load_params()
    seed = params["data"]["seed"]
    tracking.configure()
    train = pd.read_csv(path("data/prepared/train.csv"))

    hp = catboost_params()
    tuned = (
        "iterations" in json.loads(path("reports/best_params.json").read_text())
        if path("reports/best_params.json").exists()
        else False
    )
    if not tuned:
        # No tuned iteration count: pick one with early stopping on an inner split.
        rng = np.random.default_rng(seed + 1)
        mask = rng.random(len(train)) < 0.15
        probe = CatBoostRegressor(
            **hp, early_stopping_rounds=params["model"]["early_stopping_rounds"]
        )
        probe.fit(pool(train[~mask]), eval_set=pool(train[mask]), use_best_model=True)
        hp["iterations"] = int(probe.get_best_iteration()) + 1

    start = time.time()
    model = CatBoostRegressor(**hp)
    model.fit(pool(train))
    seconds = time.time() - start

    model_path = path(str(MODEL_PATH))
    model_path.parent.mkdir(exist_ok=True)
    model.save_model(str(model_path))

    with mlflow.start_run(run_name="train-catboost") as run:
        mlflow.set_tags({"stage": "train", "git_sha": tracking.git_sha(), "model": "catboost"})
        mlflow.log_params({k: v for k, v in hp.items() if k not in ("verbose",)})
        mlflow.log_params({"n_train": len(train), "features": ",".join(FEATURES)})
        mlflow.log_metric("train_seconds", seconds)
        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_artifact(str(path("models/location_lookup.json")), artifact_path="model")
        run_id = run.info.run_id

    info = {
        "run_id": run_id,
        "tracking_uri": mlflow.get_tracking_uri() if tracking.is_remote() else "local",
        "git_sha": tracking.git_sha(),
        "n_train": len(train),
        "train_data_sha256": file_sha256("data/prepared/train.csv"),
        "model_sha256": file_sha256(MODEL_PATH),
        "params": {k: v for k, v in hp.items() if k not in ("verbose", "allow_writing_files")},
        "train_seconds": round(seconds, 1),
    }
    path("reports").mkdir(exist_ok=True)
    path("reports/run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
