"""Export recent production rows for drift checks, or labelled rows for retraining.

  python -m monitoring.export --hours 24 --out monitoring/current.csv
  python -m monitoring.export --hours 720 --labelled-only --append-to data/production/labelled.csv
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from monitoring.db_source import fetch
from src.data import FEATURES

LABELLED_COLUMNS = ["request_id", "posted_date", "price_lkr", *FEATURES]


def to_labelled(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["actual_price"]).copy()
    df["price_lkr"] = df["actual_price"]
    df["posted_date"] = pd.to_datetime(df["created_at"], utc=True)
    return df[LABELLED_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument("--out")
    parser.add_argument("--labelled-only", action="store_true")
    parser.add_argument("--append-to")
    args = parser.parse_args()

    df = fetch(args.hours, os.getenv("EXPECTED_MODEL_VERSION") or None)
    if args.labelled_only:
        df = to_labelled(df) if len(df) else pd.DataFrame(columns=LABELLED_COLUMNS)
    if args.append_to:
        target = Path(args.append_to)
        old = pd.read_csv(target) if target.exists() and target.stat().st_size else None
        merged = df if old is None else pd.concat([old, df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["request_id"], keep="first")
        added = len(merged) - (0 if old is None else len(old))
        target.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(target, index=False)
        print(f"appended {added} new labelled rows -> {target} ({len(merged)} total)")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"exported {len(df)} rows -> {args.out}")


if __name__ == "__main__":
    main()
