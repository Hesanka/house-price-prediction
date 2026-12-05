"""Read production predictions (+ optional feedback) from Neon Postgres."""

from __future__ import annotations

import os

import pandas as pd
import psycopg

QUERY = """
SELECT p.request_id, p.created_at, p.model_version, p.source, p.predicted_price,
       p.latency_ms, p.features, f.actual_price
FROM predictions p LEFT JOIN feedback f USING (request_id)
WHERE p.created_at >= now() - (%s * interval '1 hour')
  AND (%s::text IS NULL OR p.model_version = %s::text)
ORDER BY p.created_at
"""


def fetch(hours: int, version: str | None = None) -> pd.DataFrame:
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        rows = conn.execute(QUERY, (hours, version, version)).fetchall()
    records = []
    for rid, ts, ver, source, pred, latency, features, actual in rows:
        records.append(
            {
                "request_id": rid,
                "created_at": ts,
                "model_version": ver,
                "source": source,
                "predicted_price": pred,
                "latency_ms": latency,
                "actual_price": actual,
                **(features or {}),
            }
        )
    return pd.DataFrame(records)
