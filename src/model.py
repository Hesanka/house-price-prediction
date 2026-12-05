"""Shared model helpers: build CatBoost, convert log-real predictions back to LKR."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from src.config import load_params, path
from src.data import CATEGORICAL, FEATURES, TARGET

MODEL_PATH = Path("models/model.cbm")
BEST_PARAMS = Path("reports/best_params.json")


def catboost_params(overrides: dict | None = None) -> dict:
    mp = load_params()["model"]
    params = {
        "iterations": mp["iterations"],
        "learning_rate": mp["learning_rate"],
        "depth": mp["depth"],
        "l2_leaf_reg": mp["l2_leaf_reg"],
        "loss_function": mp["loss_function"],
        "random_seed": load_params()["data"]["seed"],
        "verbose": 0,
        "allow_writing_files": False,
    }
    tuned = path(str(BEST_PARAMS))
    if mp.get("use_tuned") and tuned.exists():
        params.update(json.loads(tuned.read_text()))
    params.update(overrides or {})
    return params


def pool(df: pd.DataFrame, with_label: bool = True) -> Pool:
    return Pool(
        df[FEATURES],
        label=df[TARGET] if with_label and TARGET in df else None,
        cat_features=CATEGORICAL,
    )


def to_price(log_real: np.ndarray, lvi: np.ndarray) -> np.ndarray:
    """Invert the training target: exp(log real price) * LVI / 100."""
    return np.exp(np.asarray(log_real)) * np.asarray(lvi) / 100.0


def load_model(model_path: str | Path = MODEL_PATH) -> CatBoostRegressor:
    model = CatBoostRegressor()
    model.load_model(str(path(str(model_path))))
    return model


def predict_price(model: CatBoostRegressor, df: pd.DataFrame) -> np.ndarray:
    return to_price(model.predict(pool(df, with_label=False)), df["lvi"].to_numpy())
