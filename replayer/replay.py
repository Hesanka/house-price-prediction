"""Production traffic simulator.

The public app is a Streamlit UI (no REST API), so the replayer plays the role of a batch of
clients: it loads the *published* production model from the Hugging Face model repo (the same
artifact the app serves), validates each listing against the API contract, predicts, and sends
the same prediction / request / feedback events the app sends to the dashboard
(TELEMETRY_URL + TELEMETRY_TOKEN). Monitoring and retraining read those events from Neon.

Modes
  normal  2022-2023 eval listings (same distribution as training), no feedback
  future  Nov 2025 - Jan 2026 listings (real market shift) with delayed price feedback
  recent  Oct - Dec 2026 listings (newest scrape) with delayed price feedback
  bug     a client bug that sends land size in sqft instead of perches -> 422 contract errors

  uv run python replayer/replay.py --mode future --rows 300
Needs HF_MODEL_REPO (or a local models/ folder with --local), TELEMETRY_URL, TELEMETRY_TOKEN.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import telemetry  # noqa: E402
from app.fetch_model import load_predictor  # noqa: E402
from app.schemas import HouseFeatures  # noqa: E402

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


def request_event(version: str, status: int, latency_ms: float) -> dict:
    return {
        "event": "request",
        "event_id": str(uuid.uuid4()),
        "model_version": version,
        "path": "/predict",
        "status": status,
        "source": "replay",
        "latency_ms": round(latency_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["normal", "future", "recent", "bug"], default="normal")
    parser.add_argument("--rows", type=int, default=100)
    parser.add_argument("--start", type=int, default=0, help="offset into the source file")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-feedback", action="store_true")
    parser.add_argument("--feedback-delay", type=float, default=5.0)
    parser.add_argument("--local", action="store_true", help="use models/ instead of HF")
    args = parser.parse_args()
    if not telemetry.configured():
        raise SystemExit("Set TELEMETRY_URL and TELEMETRY_TOKEN (load .env first)")

    repo = None if args.local else os.getenv("HF_MODEL_REPO")
    if not (repo or args.local):
        raise SystemExit("Set HF_MODEL_REPO (or pass --local)")
    p = load_predictor(repo)
    print(f"model {p.version[:8]} from {repo or 'models/'}")

    source = args.mode if args.mode in ("future", "recent") else "eval"
    df = pd.read_csv(ROOT / f"data/prepared/{source}.csv")
    df = df.sample(frac=1, random_state=7).iloc[args.start : args.start + args.rows]

    events: list[dict] = []
    accepted: list[tuple[str, float, float]] = []  # request_id, predicted, actual
    for _, row in df.iterrows():
        start = time.perf_counter()
        try:
            item = HouseFeatures(**payload(row, args.mode))
        except ValidationError:
            events.append(request_event(p.version, 422, (time.perf_counter() - start) * 1000))
            continue
        result = p.predict(item)
        latency = (time.perf_counter() - start) * 1000
        request_id = str(uuid.uuid4())
        events.append(
            {
                "event": "prediction",
                "request_id": request_id,
                "model_version": p.version,
                "source": "replay",
                "predicted_price": result["predicted_price_lkr"],
                "latency_ms": round(latency, 2),
                "location_known": result["location_known"],
                "features": result["features"],
            }
        )
        events.append(request_event(p.version, 200, latency))
        accepted.append((request_id, result["predicted_price_lkr"], float(row["price_lkr"])))

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        sent = list(pool.map(lambda e: telemetry.deliver(e, wait=True), events))
    codes = pd.Series([e.get("status", "prediction") for e in events]).value_counts().to_dict()
    print(
        f"{len(df)} listings -> {codes}; {sum(sent)}/{len(events)} events delivered "
        f"in {time.time() - t0:.1f}s"
    )
    if accepted:
        ape = [abs(pred - actual) / actual for _, pred, actual in accepted]
        print(f"MAPE vs listed price on accepted rows: {sum(ape) / len(ape):.3f}")

    if args.mode in ("future", "recent") and not args.no_feedback and accepted:
        print(f"sending feedback in {args.feedback_delay}s ...")
        time.sleep(args.feedback_delay)
        feedback = [
            {"event": "feedback", "request_id": rid, "actual_price": actual}
            for rid, _, actual in accepted
        ]
        with ThreadPoolExecutor(args.workers) as pool:
            ok = list(pool.map(lambda e: telemetry.deliver(e, wait=True), feedback))
        print(f"feedback delivered {sum(ok)}/{len(ok)}")


if __name__ == "__main__":
    main()
