"""Regression metrics on the LKR price scale (and the log scale the model is trained on)."""

import numpy as np


def regression_metrics(y_true_price, y_pred_price) -> dict[str, float]:
    y = np.asarray(y_true_price, dtype=float)
    p = np.asarray(y_pred_price, dtype=float)
    err = p - y
    ape = np.abs(err) / y
    log_err = np.log(p) - np.log(y)
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ly = np.log(y)
    return {
        "mape": float(np.mean(ape)),
        "median_ape": float(np.median(ape)),
        "within_10pct": float(np.mean(ape <= 0.10)),
        "within_20pct": float(np.mean(ape <= 0.20)),
        "mae_lkr": float(np.mean(np.abs(err))),
        "rmse_lkr": float(np.sqrt(np.mean(err**2))),
        "r2": 1.0 - ss_res / ss_tot if ss_tot else float("nan"),
        "rmse_log": float(np.sqrt(np.mean(log_err**2))),
        "r2_log": 1.0 - float(np.sum(log_err**2)) / float(np.sum((ly - ly.mean()) ** 2)),
        "n": int(len(y)),
    }
