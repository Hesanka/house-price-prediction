"""Synthetic fixtures: tests never need the real (DVC-tracked) dataset."""

import json

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor, Pool

from src.data import CATEGORICAL, FEATURES

SUBS = {
    "colombo": ["maharagama", "nugegoda", "dehiwala"],
    "gampaha": ["negombo", "kadawatha", "ja-ela"],
    "kalutara": ["panadura", "horana", "wadduwa"],
}


def synthetic_listings(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    district = rng.choice(list(SUBS), n)
    sub = [rng.choice(SUBS[d]) for d in district]
    sqft = rng.uniform(800, 4000, n)
    perches = rng.uniform(5, 30, n)
    df = pd.DataFrame(
        {
            "district": district,
            "sub_location": sub,
            "house_sqft": sqft,
            "land_perches": perches,
            "bedrooms": rng.integers(2, 6, n),
            "bathrooms": rng.integers(1, 5, n),
            "lat": rng.uniform(6.6, 7.2, n),
            "lon": rng.uniform(79.8, 80.1, n),
            "is_brand_new": rng.integers(0, 2, n),
            "is_luxury": rng.integers(0, 2, n),
            "storeys": rng.integers(0, 4, n),
            "is_furnished": rng.integers(0, 2, n),
        }
    )
    df["log_real_price"] = 13 + 0.8 * np.log(sqft) + 0.2 * np.log(perches) + rng.normal(0, 0.1, n)
    return df


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    df = synthetic_listings()
    model = CatBoostRegressor(iterations=50, depth=4, verbose=0, allow_writing_files=False)
    model.fit(Pool(df[FEATURES], df["log_real_price"], cat_features=CATEGORICAL))
    model.save_model(str(d / "model.cbm"))
    lookup = {
        "lvi_latest_period": "2025H2",
        "lvi_latest": {"colombo": 282.9, "gampaha": 269.6, "kalutara": 233.0},
        "locations": {
            dist: {s: {"lat": 6.9, "lon": 79.9, "n": 10} for s in subs}
            for dist, subs in SUBS.items()
        },
    }
    (d / "location_lookup.json").write_text(json.dumps(lookup))
    (d / "serving_meta.json").write_text(json.dumps({"interval_log_q80": 0.3}))
    return d
