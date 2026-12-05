"""Data drift + live quality check: production inputs vs. the training reference.

Numeric features: two-sample Kolmogorov-Smirnov test. Categorical: chi-square test on
category frequencies (rare categories pooled). A feature drifts when p < drift_p_value.
Retraining is recommended when drift_share >= threshold AND enough labelled rows exist.
Writes monitoring/drift_summary.json and monitoring/drift_report.html.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.config import load_params, path
from src.data import CATEGORICAL, NUMERIC
from src.metrics import regression_metrics

OUT = Path("monitoring")


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    r = np.histogram(np.clip(ref, edges[0], edges[-1]), edges)[0] / len(ref) + 1e-6
    c = np.histogram(np.clip(cur, edges[0], edges[-1]), edges)[0] / len(cur) + 1e-6
    return float(np.sum((c - r) * np.log(c / r)))


def categorical_test(ref: pd.Series, cur: pd.Series, top: int = 15) -> tuple[float, float]:
    keep = ref.value_counts().index[:top]
    r = ref.where(ref.isin(keep), "other").value_counts()
    c = cur.where(cur.isin(keep), "other").value_counts()
    cats = r.index.union(c.index)
    r, c = r.reindex(cats, fill_value=0), c.reindex(cats, fill_value=0)
    table = np.vstack([r.to_numpy(), c.to_numpy()])
    table = table[:, table.sum(axis=0) > 0]
    _, p, _, _ = stats.chi2_contingency(table)
    # Jensen-Shannon distance as an effect size
    pr, pc = r / r.sum(), c / c.sum()
    m = (pr + pc) / 2
    js = float(np.sqrt(0.5 * (stats.entropy(pr, m) + stats.entropy(pc, m))))
    return float(p), js


def check(reference: pd.DataFrame, current: pd.DataFrame, cfg: dict) -> dict:
    features = []
    for col in NUMERIC:
        ref, cur = reference[col].dropna().to_numpy(), current[col].dropna().to_numpy()
        stat, p = stats.ks_2samp(ref, cur)
        features.append(
            {
                "feature": col,
                "type": "numeric",
                "test": "ks",
                "statistic": float(stat),
                "p_value": float(p),
                "psi": psi(ref, cur),
                "ref_mean": float(ref.mean()),
                "cur_mean": float(cur.mean()),
                "drifted": bool(p < cfg["drift_p_value"]),
            }
        )
    for col in CATEGORICAL:
        p, js = categorical_test(reference[col].astype(str), current[col].astype(str))
        features.append(
            {
                "feature": col,
                "type": "categorical",
                "test": "chi2",
                "statistic": js,
                "p_value": p,
                "drifted": bool(p < cfg["drift_p_value"]),
            }
        )
    drifted = [f["feature"] for f in features if f["drifted"]]
    return {
        "features": features,
        "drifted_features": drifted,
        "drift_share": len(drifted) / len(features),
    }


def html_report(summary: dict) -> str:
    rows = "".join(
        f"<tr style='background:{'#fde2e1' if f['drifted'] else 'white'}'><td>{f['feature']}</td>"
        f"<td>{f['test']}</td><td>{f['statistic']:.3f}</td><td>{f['p_value']:.4f}</td>"
        f"<td>{'yes' if f['drifted'] else 'no'}</td></tr>"
        for f in summary.get("features", [])
    )
    live = summary.get("live") or {}
    live_html = "".join(f"<li>{k}: {v:.4f}</li>" for k, v in live.items() if isinstance(v, float))
    return (
        f"<html><body style='font-family:system-ui;max-width:900px;margin:auto'>"
        f"<h1>Drift report</h1><p>{summary['timestamp']} - status <b>{summary['status']}</b>"
        f" - rows {summary['rows']} (labelled {summary['labelled_rows']})</p>"
        f"<p>Drift share: {summary.get('drift_share', 0):.2f} - retrain: "
        f"{summary['retrain']}</p><table border=1 cellpadding=4><tr><th>Feature</th>"
        f"<th>Test</th><th>Stat</th><th>p</th><th>Drift</th></tr>{rows}</table>"
        f"<h2>Live quality</h2><ul>{live_html or '<li>not enough labels</li>'}</ul>"
        f"</body></html>"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default="monitoring/current.csv")
    parser.add_argument("--reference", default="data/prepared/train.csv")
    args = parser.parse_args()
    cfg = load_params()["monitoring"]

    current = pd.read_csv(args.current) if Path(args.current).stat().st_size > 1 else pd.DataFrame()
    labelled = current.dropna(subset=["actual_price"]) if "actual_price" in current else current[:0]
    summary: dict = {
        "timestamp": datetime.now(UTC).isoformat(),
        "rows": int(len(current)),
        "labelled_rows": int(len(labelled)),
        "retrain": False,
        "live": None,
    }

    if len(current) < cfg["min_rows"]:
        summary.update(status="insufficient_data", drift_share=None, drifted_features=[])
    else:
        reference = pd.read_csv(path(args.reference))
        summary.update(check(reference, current, cfg))
        summary["status"] = (
            "drift" if summary["drift_share"] >= cfg["drift_share_threshold"] else "ok"
        )
        if len(labelled) >= 20:
            summary["live"] = regression_metrics(
                labelled["actual_price"], labelled["predicted_price"]
            )
        summary["retrain"] = bool(
            summary["status"] == "drift" and len(labelled) >= cfg["min_labelled_rows"]
        )

    OUT.mkdir(exist_ok=True)
    (OUT / "drift_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (OUT / "drift_report.html").write_text(html_report(summary), encoding="utf-8")
    if gh := os.getenv("GITHUB_OUTPUT"):
        with open(gh, "a") as fh:
            fh.write(f"retrain={'true' if summary['retrain'] else 'false'}\n")
    print(
        json.dumps(
            {
                k: summary.get(k)
                for k in (
                    "status",
                    "rows",
                    "labelled_rows",
                    "drift_share",
                    "drifted_features",
                    "retrain",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
