"""Production traffic simulator: replay listings against the deployed API.

Modes
  normal  2022-2023 eval listings (same distribution as training), no feedback
  future  Nov 2025 - Jan 2026 listings (real market shift) with delayed price feedback
  recent  Oct - Dec 2026 listings (newest scrape) with delayed price feedback
  bug     a client bug that sends land size in sqft instead of perches -> 422 contract errors

  uv run python replayer/replay.py https://USER-SPACE.hf.space --mode future --rows 300
Set PREDICT_API_KEY in the environment if the Space enforces an API key.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "district",
    "sub_location",
    "house_sqft",
    "land_perches",
    "bedrooms",
    "bathrooms",
    "storeys",
    "is_brand_new",
    "is_luxury",
    "is_furnished",
]


def payload(row: pd.Series, mode: str) -> dict:
    body = {k: row[k] for k in FIELDS}
    for k in ("bedrooms", "bathrooms", "storeys"):
        body[k] = int(body[k])
    for k in ("is_brand_new", "is_luxury", "is_furnished"):
        body[k] = bool(body[k])
    body["house_sqft"] = float(body["house_sqft"])
    body["land_perches"] = float(body["land_perches"])
    if mode == "bug":
        body["land_perches"] = round(body["land_perches"] * 272.25, 1)  # sqft, not perches
    return body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--mode", choices=["normal", "future", "recent", "bug"], default="normal")
    parser.add_argument("--rows", type=int, default=100)
    parser.add_argument("--start", type=int, default=0, help="offset into the source file")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-feedback", action="store_true")
    parser.add_argument("--feedback-delay", type=float, default=5.0)
    args = parser.parse_args()

    source = args.mode if args.mode in ("future", "recent") else "eval"
    df = pd.read_csv(ROOT / f"data/prepared/{source}.csv")
    df = df.sample(frac=1, random_state=7).iloc[args.start : args.start + args.rows]
    headers = {"X-API-Key": os.getenv("PREDICT_API_KEY", "")}
    client = httpx.Client(base_url=args.url.rstrip("/"), timeout=60, headers=headers)

    def send(item: tuple[int, pd.Series]) -> tuple[int, dict | None, float]:
        _, row = item
        r = client.post("/predict", json=payload(row, args.mode))
        return r.status_code, (r.json() if r.status_code == 200 else None), row["price_lkr"]

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(send, df.iterrows()))
    codes = pd.Series([c for c, _, _ in results]).value_counts().to_dict()
    ok = [(b, actual) for c, b, actual in results if c == 200]
    print(f"{len(results)} requests in {time.time() - t0:.1f}s; status counts {codes}")
    if ok:
        ape = [abs(b["predicted_price_lkr"] - a) / a for b, a in ok]
        print(f"MAPE vs listed price on accepted rows: {sum(ape) / len(ape):.3f}")

    if args.mode in ("future", "recent") and not args.no_feedback and ok:
        print(f"sending feedback in {args.feedback_delay}s ...")
        time.sleep(args.feedback_delay)

        def fb(item):
            body, actual = item
            return client.post(
                "/feedback",
                json={"request_id": body["request_id"], "actual_price_lkr": float(actual)},
            ).status_code

        with ThreadPoolExecutor(args.workers) as pool:
            fcodes = pd.Series(list(pool.map(fb, ok))).value_counts().to_dict()
        print(f"feedback status counts {fcodes}")


if __name__ == "__main__":
    main()
