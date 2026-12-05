"""Prepare stage: validate, clean, engineer features and split the house listings.

Inputs  (DVC tracked): cleaned ikman.lk listings for 2022-2023 and Dec 2025 - Jan 2026,
                       CBSL land valuation indicator (LVI) by district.
Outputs: data/prepared/{train,eval,future}.csv and models/location_lookup.json

Prices are deflated by the district residential LVI of the half-year the ad was posted,
so the model learns a time-invariant "real" price. At serving time the prediction is
re-inflated with the latest LVI, which lets the model extrapolate to today's market.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from src.config import load_params, path
from src.ingest import load_raw_ikman

SQFT_PER_PERCH = 272.25

CATEGORICAL = ["district", "sub_location"]
NUMERIC = [
    "house_sqft",
    "land_perches",
    "bedrooms",
    "bathrooms",
    "lat",
    "lon",
    "is_brand_new",
    "is_luxury",
    "storeys",
    "is_furnished",
]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "log_real_price"

# Text after these markers is page boilerplate (seller info, "similar ads", footer).
_BOILERPLATE = re.compile(
    r"(click to show phone number|member since|for sale by|more ads from|similar ads|"
    r"stay alert: avoid online scams|visit member's shop)",
    re.IGNORECASE,
)
_STOREY_PATTERNS = [
    (3, re.compile(r"\b(three|3|triple)[\s-]*(stor(e)?y|stor(e)?ies|floor)", re.I)),
    (2, re.compile(r"\b(two|2|double)[\s-]*(stor(e)?y|stor(e)?ies|floor)|\bupstairs?\b", re.I)),
    (1, re.compile(r"\b(single|one|1)[\s-]*(stor(e)?y|floor)", re.I)),
]


# --------------------------------------------------------------------------- text features
def clean_description(text: object) -> str:
    if not isinstance(text, str):
        return ""
    match = _BOILERPLATE.search(text)
    return (text[: match.start()] if match else text).lower()


def storeys_from_text(text: str) -> int:
    """Return 1/2/3 when the ad states the number of storeys, otherwise 0 (unknown)."""
    for value, pattern in _STOREY_PATTERNS:
        if pattern.search(text):
            return value
    return 0


def text_features(descriptions: pd.Series) -> pd.DataFrame:
    text = descriptions.map(clean_description)
    return pd.DataFrame(
        {
            "is_brand_new": text.str.contains(
                r"brand[\s-]*new|newly built|newly constructed"
            ).astype(int),
            "is_luxury": text.str.contains(r"luxur").astype(int),
            "storeys": text.map(storeys_from_text).astype(int),
            "is_furnished": (
                text.str.contains(r"furnished") & ~text.str.contains(r"unfurnished")
            ).astype(int),
        },
        index=descriptions.index,
    )


# --------------------------------------------------------------------------- LVI deflator
def load_lvi(file: str | None = None) -> dict[tuple[str, str], float]:
    """{(district, '2023H1'): index} for residential land, Western Province districts."""
    params = load_params()
    raw = pd.read_csv(path(file or params["data"]["lvi_file"]), encoding="utf-8-sig")
    raw = raw[raw["Type"].str.strip().str.lower() == "residential"]
    period_cols = [c for c in raw.columns if re.fullmatch(r"\d{4} H[12]", str(c))]
    out: dict[tuple[str, str], float] = {}
    for _, row in raw.iterrows():
        district = str(row["District"]).strip().lower()
        for col in period_cols:
            out[(district, col.replace(" ", ""))] = float(row[col])
    return out


def latest_period(lvi: dict[tuple[str, str], float]) -> str:
    return max(p for _, p in lvi)


def period_of(ts: pd.Series, lvi: dict[tuple[str, str], float]) -> pd.Series:
    period = ts.dt.year.astype(str) + np.where(ts.dt.month <= 6, "H1", "H2")
    latest = latest_period(lvi)
    return period.where(period <= latest, latest)  # beyond published index -> latest value


def lvi_for(district: pd.Series, period: pd.Series, lvi: dict) -> pd.Series:
    return pd.Series(
        [lvi.get((d, p), np.nan) for d, p in zip(district, period, strict=True)],
        index=district.index,
    )


# --------------------------------------------------------------------------- cleaning
def load_listings(files: list[str]) -> pd.DataFrame:
    frames = [pd.read_csv(path(f), low_memory=False) for f in files]
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Apply the data contract; drop rows that violate it. Returns model-ready frame."""
    p = (params or load_params())["data"]
    df = df.copy()
    df["district"] = df["district"].astype(str).str.strip().str.lower()
    df["sub_location"] = df["sub_location"].astype(str).str.strip().str.lower()
    df = df[df["district"].isin(p["districts"])]

    for col in ["price_lkr", "house_sqft", "land_sqft", "bedrooms", "bathrooms", "lat", "lon"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["land_perches"] = (df["land_sqft"] / SQFT_PER_PERCH).round(2)
    df["posted_date"] = pd.to_datetime(df["posted_date"], errors="coerce", utc=True)
    df = df.dropna(
        subset=["price_lkr", "house_sqft", "land_perches", "bedrooms", "bathrooms", "posted_date"]
    )

    ppsf = df["price_lkr"] / df["house_sqft"]
    mask = (
        df["price_lkr"].between(p["min_price_lkr"], p["max_price_lkr"])
        & df["house_sqft"].between(p["min_house_sqft"], p["max_house_sqft"])
        & df["land_perches"].between(p["min_land_perches"], p["max_land_perches"])
        & df["bedrooms"].between(1, p["max_bedrooms"])
        & df["bathrooms"].between(1, p["max_bathrooms"])
        & ppsf.between(p["min_price_per_sqft"], p["max_price_per_sqft"])
    )
    df = df[mask]

    # Re-posted ads: same description hash + size + rooms. Keep the earliest posting.
    key = "dup_key_strict" if "dup_key_strict" in df else None
    df = df.sort_values("posted_date")
    if key:
        df = df.drop_duplicates(subset=[key], keep="first")
    df = df.drop_duplicates(
        subset=[
            "district",
            "sub_location",
            "price_lkr",
            "house_sqft",
            "land_perches",
            "bedrooms",
            "bathrooms",
        ],
        keep="first",
    )

    df = df.join(text_features(df["description"]))
    df["bedrooms"] = df["bedrooms"].astype(int)
    df["bathrooms"] = df["bathrooms"].astype(int)
    return df


def add_target(df: pd.DataFrame, lvi: dict) -> pd.DataFrame:
    df = df.copy()
    df["lvi_period"] = period_of(df["posted_date"], lvi)
    df["lvi"] = lvi_for(df["district"], df["lvi_period"], lvi)
    df = df.dropna(subset=["lvi"])
    df["real_price"] = df["price_lkr"] * 100.0 / df["lvi"]
    df[TARGET] = np.log(df["real_price"])
    return df


def build_location_lookup(df: pd.DataFrame, min_count: int = 3) -> dict:
    """Median coordinates per (district, sub_location); used to fill lat/lon at serve time."""
    geo = df.dropna(subset=["lat", "lon"])
    grouped = geo.groupby(["district", "sub_location"]).agg(
        lat=("lat", "median"), lon=("lon", "median"), n=("lat", "size")
    )
    grouped = grouped[grouped["n"] >= min_count].reset_index()
    lookup: dict[str, dict] = {}
    for district, part in grouped.groupby("district"):
        lookup[district] = {
            r.sub_location: {"lat": round(r.lat, 6), "lon": round(r.lon, 6), "n": int(r.n)}
            for r in part.itertuples()
        }
    return lookup


def fill_coordinates(df: pd.DataFrame, lookup: dict) -> pd.DataFrame:
    df = df.copy()
    for coord in ("lat", "lon"):
        mapped = [
            lookup.get(d, {}).get(s, {}).get(coord, np.nan)
            for d, s in zip(df["district"], df["sub_location"], strict=True)
        ]
        df[coord] = df[coord].fillna(pd.Series(mapped, index=df.index))
        # Unseen sub-location: fall back to the district centroid (same rule as the API).
        centroid = {
            d: float(np.median([v[coord] for v in locs.values()])) for d, locs in lookup.items()
        }
        df[coord] = df[coord].fillna(df["district"].map(centroid))
    return df


def load_production(file: str | None, lvi: dict, params: dict) -> pd.DataFrame:
    """Labelled production rows exported from the dashboard DB (monitoring.export)."""
    f = path(file) if file else None
    if f is None or not f.exists() or f.stat().st_size == 0:
        return pd.DataFrame()
    df = pd.read_csv(f)
    if df.empty:
        return df
    df["posted_date"] = pd.to_datetime(df["posted_date"], utc=True, errors="coerce")
    p = params["data"]
    df = df[df["district"].isin(p["districts"])]
    df = df[df["price_lkr"].between(p["min_price_lkr"], p["max_price_lkr"])]
    return add_target(df.dropna(subset=["posted_date"]), lvi)


OUTPUT_COLUMNS = FEATURES + ["price_lkr", "posted_date", "lvi", "real_price", TARGET]


def main() -> None:
    params = load_params()
    dp = params["data"]
    lvi = load_lvi()

    history = add_target(clean(load_listings(dp["history_files"]), params), lvi)
    future = add_target(clean(load_listings(dp["future_files"]), params), lvi)

    lookup = build_location_lookup(history)
    history = fill_coordinates(history, lookup)
    future = fill_coordinates(future, lookup)

    # Newest scrape (Dec 2026, raw ikman format): second out-of-time test + replay batch.
    recent = pd.DataFrame(columns=OUTPUT_COLUMNS)
    if dp.get("recent_file"):
        raw_recent = load_raw_ikman(
            dp["recent_file"], dp["recent_scraped_on"], dp.get("recent_exclude_files")
        )
        recent = fill_coordinates(add_target(clean(raw_recent, params), lvi), lookup)

    rng = np.random.default_rng(dp["seed"])
    is_eval = rng.random(len(history)) < dp["eval_frac"]
    train, eval_ = history[~is_eval], history[is_eval]

    # Continuous training: labelled production feedback joins TRAIN only, so the
    # champion/challenger gate always compares on the same untouched eval split.
    production = load_production(dp.get("production_file"), lvi, params)
    if len(production):
        train = pd.concat([train, production], ignore_index=True)
        print(f"added {len(production)} labelled production rows to train")

    out_dir = path("data/prepared")
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = (("train", train), ("eval", eval_), ("future", future), ("recent", recent))
    for name, frame in splits:
        frame[OUTPUT_COLUMNS].to_csv(out_dir / f"{name}.csv", index=False)

    models_dir = path("models")
    models_dir.mkdir(exist_ok=True)
    meta = {
        "lvi_latest_period": latest_period(lvi),
        "lvi_latest": {d: lvi[(d, latest_period(lvi))] for d in dp["districts"]},
        "locations": lookup,
    }
    (models_dir / "location_lookup.json").write_text(json.dumps(meta, indent=1))

    print(f"train={len(train)} eval={len(eval_)} future={len(future)} recent={len(recent)}")
    print(f"sub_locations with coordinates: {sum(len(v) for v in lookup.values())}")


if __name__ == "__main__":
    main()
