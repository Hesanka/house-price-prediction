"""Compare baselines (Linear Regression, Decision Tree) against gradient-boosting ensembles.

Every candidate is trained on the same train split and scored on
  * eval   - random 20% hold-out of 2022-2023 listings
  * future - Dec 2025 / Jan 2026 listings (out-of-time test)
Results go to MLflow (DagsHub) and reports/experiments.{json,md}.
"""

from __future__ import annotations

import json
import time

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src import tracking
from src.config import load_params, path
from src.data import CATEGORICAL, FEATURES, NUMERIC, TARGET
from src.metrics import regression_metrics
from src.model import catboost_params, pool, to_price


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = path("data/prepared")
    return tuple(pd.read_csv(d / f"{n}.csv") for n in ("train", "eval", "future"))


def sklearn_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES]


def linear_model():
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CATEGORICAL),
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ]
    )
    return make_pipeline(pre, LinearRegression())


def tree_model(seed: int):
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CATEGORICAL),
            ("num", SimpleImputer(strategy="median"), NUMERIC),
        ]
    )
    return make_pipeline(
        pre, DecisionTreeRegressor(max_depth=12, min_samples_leaf=10, random_state=seed)
    )


def as_category(train: pd.DataFrame, *others: pd.DataFrame) -> list[pd.DataFrame]:
    """Consistent pandas categories for LightGBM / XGBoost native categorical support."""
    out = []
    cats = {c: pd.CategoricalDtype(sorted(train[c].astype(str).unique())) for c in CATEGORICAL}
    for frame in (train, *others):
        f = frame[FEATURES].copy()
        for c in CATEGORICAL:
            f[c] = f[c].astype(str).astype(cats[c])
        out.append(f)
    return out


def run() -> list[dict]:
    params = load_params()
    seed = params["data"]["seed"]
    train, eval_, future = load_splits()
    y = train[TARGET]
    results = []

    def record(name: str, family: str, pred_eval_log, pred_future_log, seconds: float, hp: dict):
        m_eval = regression_metrics(eval_["price_lkr"], to_price(pred_eval_log, eval_["lvi"]))
        m_fut = regression_metrics(future["price_lkr"], to_price(pred_future_log, future["lvi"]))
        row = {
            "model": name,
            "family": family,
            "train_seconds": round(seconds, 1),
            "eval": m_eval,
            "future": m_fut,
        }
        results.append(row)
        with mlflow.start_run(run_name=f"exp-{name}"):
            mlflow.set_tags(
                {"stage": "experiment", "family": family, "git_sha": tracking.git_sha()}
            )
            mlflow.log_params({k: v for k, v in hp.items() if not isinstance(v, (list, dict))})
            mlflow.log_metrics({f"eval_{k}": v for k, v in m_eval.items()})
            mlflow.log_metrics({f"future_{k}": v for k, v in m_fut.items()})
            mlflow.log_metric("train_seconds", seconds)
        print(
            f"{name:<22} eval MAPE={m_eval['mape']:.3f} R2={m_eval['r2_log']:.3f} | "
            f"future MAPE={m_fut['mape']:.3f}"
        )

    # --- Baselines --------------------------------------------------------------------
    for name, est in (("linear_regression", linear_model()), ("decision_tree", tree_model(seed))):
        t = time.time()
        est.fit(sklearn_frame(train), y)
        record(
            name,
            "baseline",
            est.predict(sklearn_frame(eval_)),
            est.predict(sklearn_frame(future)),
            time.time() - t,
            {"estimator": name},
        )

    tr_c, ev_c, fu_c = as_category(train, eval_, future)

    # --- LightGBM ---------------------------------------------------------------------
    hp = {
        "n_estimators": 1500,
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "verbose": -1,
    }
    t = time.time()
    est = lgb.LGBMRegressor(**hp).fit(tr_c, y)
    record("lightgbm", "ensemble", est.predict(ev_c), est.predict(fu_c), time.time() - t, hp)

    # --- XGBoost ----------------------------------------------------------------------
    hp = {
        "n_estimators": 1500,
        "learning_rate": 0.03,
        "max_depth": 8,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "tree_method": "hist",
        "enable_categorical": True,
        "max_cat_to_onehot": 1,
        "random_state": seed,
    }
    t = time.time()
    est = xgb.XGBRegressor(**hp).fit(tr_c, y)
    record("xgboost", "ensemble", est.predict(ev_c), est.predict(fu_c), time.time() - t, hp)

    # --- CatBoost (default params from params.yaml, untuned) --------------------------
    hp = catboost_params({"iterations": 1500})
    hp.pop("use_tuned", None)
    t = time.time()
    est = CatBoostRegressor(**hp).fit(pool(train))
    record(
        "catboost",
        "ensemble",
        est.predict(pool(eval_, False)),
        est.predict(pool(future, False)),
        time.time() - t,
        hp,
    )

    return results


def write_reports(results: list[dict]) -> None:
    out = path("reports")
    out.mkdir(exist_ok=True)
    (out / "experiments.json").write_text(json.dumps(results, indent=2))
    lines = [
        "| Model | Type | Eval MAPE | Eval Median APE | Eval R² (log) | Eval within 20% "
        "| Future MAPE | Future R² (log) | Train s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda r: r["eval"]["mape"]):
        e, f = r["eval"], r["future"]
        lines.append(
            f"| {r['model']} | {r['family']} | {e['mape']:.3f} | {e['median_ape']:.3f} | "
            f"{e['r2_log']:.3f} | {e['within_20pct']:.1%} | {f['mape']:.3f} | "
            f"{f['r2_log']:.3f} | {r['train_seconds']} |"
        )
    (out / "experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    tracking.configure("western-house-price-experiments")
    np.random.seed(load_params()["data"]["seed"])
    write_reports(run())


if __name__ == "__main__":
    main()
