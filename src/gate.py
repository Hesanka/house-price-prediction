"""Champion / challenger quality gate.

Both models are scored on the same eval split. The challenger passes when
    challenger_mape <= champion_mape - gate.min_improvement
First model: pass only when ALLOW_FIRST_MODEL=1 *and* the registry reports no champion;
network / auth errors fail closed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

from src import tracking
from src.config import load_params, path
from src.metrics import regression_metrics
from src.model import MODEL_PATH, load_model, predict_price
from src.registry import download_champion


def score(model_path: Path, eval_: pd.DataFrame) -> dict:
    return regression_metrics(eval_["price_lkr"], predict_price(load_model(model_path), eval_))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default="reports/gate_report.md")
    args = parser.parse_args()
    gate = load_params()["gate"]
    metric, delta = gate["metric"], gate["min_improvement"]

    tracking.configure()
    eval_ = pd.read_csv(path("data/prepared/eval.csv"))
    challenger = score(path(str(MODEL_PATH)), eval_)

    with tempfile.TemporaryDirectory() as tmp:
        champ_path = download_champion(Path(tmp))
        champion = score(champ_path, eval_) if champ_path else None

    if champion is None:
        passed = os.getenv("ALLOW_FIRST_MODEL") == "1"
        verdict = (
            "PASS - first model bootstrap (ALLOW_FIRST_MODEL=1)"
            if passed
            else "FAIL - no champion found and ALLOW_FIRST_MODEL is not set"
        )
    else:
        passed = challenger[metric] <= champion[metric] - delta
        verdict = "PASS" if passed else "FAIL"

    rows = ["mape", "median_ape", "within_20pct", "r2_log", "rmse_log", "mae_lkr"]
    lines = [
        f"## Quality gate: {verdict}",
        "",
        f"Rule: challenger `{metric}` <= champion `{metric}` - {delta} on "
        f"{challenger['n']} eval listings.",
        "",
        "| Metric | Champion | Challenger |",
        "|---|---|---|",
    ]
    for m in rows:
        champ = f"{champion[m]:.4f}" if champion else "n/a"
        lines.append(f"| {m} | {champ} | {challenger[m]:.4f} |")
    report = "\n".join(lines) + "\n"
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(report, encoding="utf-8")
    Path("reports/gate_result.json").write_text(
        json.dumps({"passed": passed, "challenger": challenger, "champion": champion}, indent=2)
    )
    print(report)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
