"""Convert raw ikman.lk scrapes (scraper output format) into the listing schema used by
`src.data.clean`.

Raw columns: source, listing_url, title, price_lkr, bedrooms, bathrooms, house_sqft,
land_perches, posted_on_text ("05 Dec 3:40 pm"), sublocation ("Panadura,"), district,
description_raw, address.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src.config import path

SQFT_PER_PERCH = 272.25


def parse_posted(text: pd.Series, scraped_on: str) -> pd.Series:
    """'05 Dec 3:40 pm' has no year: use the scrape year, minus one if that lands in the
    future (e.g. a 'Dec' ad scraped in January)."""
    ref = pd.Timestamp(scraped_on)
    raw = text.astype(str).str.strip()
    parsed = pd.to_datetime(f"{ref.year} " + raw, format="%Y %d %b %I:%M %p", errors="coerce")
    future = parsed > ref + pd.Timedelta(days=1)
    parsed[future] = parsed[future] - pd.DateOffset(years=1)
    # Asia/Colombo local time -> UTC, like the other sources
    return parsed.dt.tz_localize("Asia/Colombo").dt.tz_convert("UTC")


def dup_key(df: pd.DataFrame) -> pd.Series:
    """Same idea as dup_key_strict in the cleaned files: description hash + size + rooms."""
    desc = df["description_raw"].fillna("").str.lower().str.slice(0, 300)
    digest = desc.map(lambda s: hashlib.md5(s.encode()).hexdigest()[:12])
    return (
        digest
        + "|"
        + df["house_sqft"].round().astype("Int64").astype(str)
        + "|"
        + df["land_sqft"].round().astype("Int64").astype(str)
        + "|"
        + df["bedrooms"].astype("Int64").astype(str)
        + "|"
        + df["bathrooms"].astype("Int64").astype(str)
    )


def load_raw_ikman(
    file: str, scraped_on: str, exclude_files: list[str] | None = None
) -> pd.DataFrame:
    df = pd.read_csv(path(file))
    seen: set[str] = set()
    for other in exclude_files or []:
        seen |= set(pd.read_csv(path(other), usecols=["listing_url"])["listing_url"])
    overlap = df["listing_url"].isin(seen)
    if overlap.any():
        print(f"{file}: dropping {int(overlap.sum())} ads already present in older scrapes")
    df = df[~overlap].copy()

    for col in ("price_lkr", "house_sqft", "land_perches", "bedrooms", "bathrooms"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    out = pd.DataFrame(
        {
            "district": df["district"].astype(str).str.strip().str.lower(),
            "sub_location": df["sublocation"]
            .astype(str)
            .str.strip()
            .str.rstrip(",")
            .str.strip()
            .str.lower(),
            "address": df["address"],
            "price_lkr": df["price_lkr"],
            "house_sqft": df["house_sqft"],
            "land_sqft": df["land_perches"] * SQFT_PER_PERCH,
            "bedrooms": df["bedrooms"],
            "bathrooms": df["bathrooms"],
            "posted_date": parse_posted(df["posted_on_text"], scraped_on),
            "description": df["description_raw"],
            "lat": np.nan,
            "lon": np.nan,
            "listing_url": df["listing_url"],
        }
    )
    out["description_raw"] = df["description_raw"]
    out["dup_key_strict"] = dup_key(out)
    return out.drop(columns=["description_raw"])
