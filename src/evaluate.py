"""Evaluate the trained model and produce SHAP explanations.

Outputs
  reports/eval_metrics.json     metrics on eval (random hold-out), future (Nov 2025 - Jan 2026)
                                and recent (Oct - Dec 2026), both out-of-time
  reports/shap_importance.json  mean |SHAP| per feature (consumed by the dashboard)
  reports/figures/*.png         SHAP beeswarm, bar, dependence, waterfall + diagnostics
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from src.config import path  # noqa: E402
from src.data import CATEGORICAL, FEATURES  # noqa: E402
from src.metrics import regression_metrics  # noqa: E402
from src.model import load_model, pool, predict_price  # noqa: E402

FIG = path("reports/figures")
LABELS = {
    "district": "District",
    "sub_location": "Sub-location",
    "house_sqft": "Floor area (sqft)",
    "land_perches": "Land (perches)",
    "bedrooms": "Bedrooms",
    "bathrooms": "Bathrooms",
    "lat": "Latitude",
    "lon": "Longitude",
    "is_brand_new": "Brand new",
    "is_luxury": "Luxury",
    "storeys": "Storeys",
    "is_furnished": "Furnished",
}


def shap_values(model, df: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Exact TreeSHAP from CatBoost (handles categorical features natively)."""
    raw = model.get_feature_importance(pool(df, with_label=False), type="ShapValues")
    return raw[:, :-1], float(raw[0, -1])


def display_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric copy for colouring SHAP plots (categories -> codes)."""
    out = df[FEATURES].copy()
    for c in CATEGORICAL:
        out[c] = out[c].astype("category").cat.codes
    return out.rename(columns=LABELS)


def save(fig_name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG / fig_name, dpi=130, bbox_inches="tight")
    plt.close("all")


def shap_report(model, eval_: pd.DataFrame) -> dict:
    sample = eval_.sample(min(3000, len(eval_)), random_state=0)
    values, base = shap_values(model, sample)
    names = [LABELS[f] for f in FEATURES]
    explanation = shap.Explanation(
        values=values,
        base_values=np.full(len(values), base),
        data=display_frame(sample).to_numpy(),
        feature_names=names,
    )

    shap.plots.beeswarm(explanation, max_display=12, show=False)
    plt.title("SHAP summary - impact on log(real price)")
    save("shap_summary.png")

    shap.plots.bar(explanation, max_display=12, show=False)
    plt.title("Mean |SHAP| - global feature importance")
    save("shap_importance.png")

    for feat in ("house_sqft", "land_perches", "lat", "bathrooms"):
        idx = FEATURES.index(feat)
        shap.plots.scatter(explanation[:, idx], color=explanation, show=False)
        save(f"shap_dependence_{feat}.png")

    # Local explanation for one typical listing (closest to median predicted price).
    preds = model.predict(pool(sample, with_label=False))
    i = int(np.argmin(np.abs(preds - np.median(preds))))
    local = shap.Explanation(
        values=values[i],
        base_values=base,
        data=sample[FEATURES].iloc[i].to_numpy(),
        feature_names=names,
    )
    shap.plots.waterfall(local, max_display=12, show=False)
    plt.title("Why this price? (one eval listing, log scale)")
    save("shap_waterfall_example.png")

    importance = np.abs(values).mean(axis=0)
    order = np.argsort(importance)[::-1]
    return {
        "base_value_log": base,
        "features": [
            {"feature": FEATURES[j], "label": names[j], "mean_abs_shap": float(importance[j])}
            for j in order
        ],
    }


def diagnostics(eval_: pd.DataFrame, pred: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(eval_["price_lkr"] / 1e6, pred / 1e6, s=4, alpha=0.3)
    lim = [1, float(np.percentile(eval_["price_lkr"], 99.5) / 1e6)]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Actual price (LKR mn)",
        ylabel="Predicted price (LKR mn)",
        title="Predicted vs actual (eval)",
    )
    save("pred_vs_actual.png")

    ape = np.abs(pred - eval_["price_lkr"]) / eval_["price_lkr"]
    frame = pd.DataFrame({"district": eval_["district"], "ape": ape})
    frame.boxplot(column="ape", by="district", showfliers=False)
    plt.suptitle("")
    plt.title("Absolute % error by district (eval)")
    plt.ylabel("APE")
    save("error_by_district.png")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    model = load_model()
    eval_ = pd.read_csv(path("data/prepared/eval.csv"))
    future = pd.read_csv(path("data/prepared/future.csv"))
    recent = pd.read_csv(path("data/prepared/recent.csv"))

    pred_eval = predict_price(model, eval_)
    pred_future = predict_price(model, future)
    pred_recent = predict_price(model, recent) if len(recent) else None
    metrics = {
        "eval": regression_metrics(eval_["price_lkr"], pred_eval),
        "future": regression_metrics(future["price_lkr"], pred_future),
        "by_district": {
            d: regression_metrics(part["price_lkr"], pred_eval[part.index])
            for d, part in eval_.groupby("district")
        },
    }
    if pred_recent is not None:
        metrics["recent"] = regression_metrics(recent["price_lkr"], pred_recent)
        metrics["recent_by_district"] = {
            d: regression_metrics(part["price_lkr"], pred_recent[part.index])
            for d, part in recent.groupby("district")
        }
    # Flat keys used by the gate and the dashboard.
    metrics.update(
        {
            k: metrics["eval"][k]
            for k in ("mape", "median_ape", "r2", "r2_log", "rmse_log", "mae_lkr", "within_20pct")
        }
    )
    metrics["future_mape"] = metrics["future"]["mape"]
    metrics["recent_mape"] = metrics.get("recent", {}).get("mape")

    diagnostics(eval_, pred_eval)
    importance = shap_report(model, eval_)

    # 80% empirical band of |log error| -> price range shown to users at serving time.
    abs_log_err = np.abs(np.log(pred_eval) - np.log(eval_["price_lkr"].to_numpy()))
    metrics["interval_log_q80"] = float(np.quantile(abs_log_err, 0.8))
    path("models/serving_meta.json").write_text(
        json.dumps({"interval_log_q80": metrics["interval_log_q80"]}, indent=2)
    )

    path("reports/eval_metrics.json").write_text(json.dumps(metrics, indent=2))
    path("reports/shap_importance.json").write_text(json.dumps(importance, indent=2))

    try:  # attach to the training run when tracking is configured
        import mlflow

        from src import tracking

        tracking.configure()
        run_id = json.loads(path("reports/run_info.json").read_text())["run_id"]
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({f"eval_{k}": v for k, v in metrics["eval"].items()})
            mlflow.log_metrics({f"future_{k}": v for k, v in metrics["future"].items()})
            mlflow.log_metrics({f"recent_{k}": v for k, v in metrics.get("recent", {}).items()})
            mlflow.log_artifacts(str(FIG), artifact_path="figures")
            mlflow.log_artifact(str(path("reports/shap_importance.json")))
    except Exception as exc:  # noqa: BLE001
        print(f"MLflow logging skipped: {exc}")

    print(
        json.dumps(
            {k: metrics[k] for k in ("mape", "median_ape", "r2_log", "future_mape", "recent_mape")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
