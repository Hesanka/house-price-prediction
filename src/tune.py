"""Optuna hyper-parameter search for CatBoost (TPE sampler, early stopping on an inner split).

The eval split is never touched here: a 15% validation slice is carved out of the train
split, so the reported eval metrics stay an unbiased estimate.
Best parameters are written to reports/best_params.json (read by src.train).
"""

from __future__ import annotations

import json

import mlflow
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor

from src import tracking
from src.config import load_params, path
from src.model import catboost_params, pool


def objective_factory(inner_train: pd.DataFrame, inner_valid: pd.DataFrame, seed: int):
    def objective(trial: optuna.Trial) -> float:
        hp = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "border_count": trial.suggest_categorical("border_count", [64, 128, 254]),
            "one_hot_max_size": trial.suggest_categorical("one_hot_max_size", [2, 4, 10]),
        }
        model = CatBoostRegressor(
            **catboost_params({**hp, "iterations": 3000}),
            early_stopping_rounds=100,
        )
        model.fit(pool(inner_train), eval_set=pool(inner_valid), use_best_model=True)
        trial.set_user_attr("best_iteration", int(model.get_best_iteration()) + 1)
        return float(model.get_best_score()["validation"]["RMSE"])

    return objective


def main() -> None:
    params = load_params()
    seed = params["data"]["seed"]
    tracking.configure("western-house-price-tuning")
    train = pd.read_csv(path("data/prepared/train.csv"))
    rng = np.random.default_rng(seed + 1)
    valid_mask = rng.random(len(train)) < 0.15
    inner_train, inner_valid = train[~valid_mask], train[valid_mask]

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(
        objective_factory(inner_train, inner_valid, seed),
        n_trials=params["tuning"]["n_trials"],
        timeout=params["tuning"]["timeout_sec"],
        show_progress_bar=False,
    )

    best = dict(study.best_params)
    best["iterations"] = study.best_trial.user_attrs["best_iteration"]
    out = path("reports")
    out.mkdir(exist_ok=True)
    (out / "best_params.json").write_text(json.dumps(best, indent=2))
    frame = study.trials_dataframe()
    keep = ["number", "value", "duration"] + [c for c in frame if c.startswith("params_")]
    trials = frame[keep]
    trials.to_csv(out / "tuning_trials.csv", index=False)

    with mlflow.start_run(run_name="optuna-catboost"):
        mlflow.set_tags({"stage": "tuning", "git_sha": tracking.git_sha()})
        mlflow.log_params(best)
        mlflow.log_metric("best_valid_rmse_log", study.best_value)
        mlflow.log_metric("n_trials", len(study.trials))
        mlflow.log_artifact(str(out / "tuning_trials.csv"))
    print(f"best valid RMSE(log)={study.best_value:.4f} after {len(study.trials)} trials")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
