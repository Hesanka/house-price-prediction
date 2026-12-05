"""Load the CatBoost model + serving metadata and produce explained predictions."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from app.schemas import HouseFeatures

CATEGORICAL = ["district", "sub_location"]
FEATURES = CATEGORICAL + [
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
LABELS = {
    "district": "District",
    "sub_location": "Sub-location",
    "house_sqft": "Floor area",
    "land_perches": "Land size",
    "bedrooms": "Bedrooms",
    "bathrooms": "Bathrooms",
    "lat": "Latitude",
    "lon": "Longitude",
    "is_brand_new": "Brand new",
    "is_luxury": "Luxury",
    "storeys": "Storeys",
    "is_furnished": "Furnished",
}

ROOT = Path(os.getenv("APP_ROOT", Path(__file__).resolve().parents[1]))


def read_version() -> str:
    """Git SHA of the release: version.txt (written at release/download time) or MODEL_VERSION."""
    for f in (ROOT / "version.txt", ROOT / "models" / "version.txt"):
        if f.exists():
            return f.read_text().strip()
    return os.getenv("MODEL_VERSION", "dev")


class Predictor:
    def __init__(self, model_dir: Path | None = None):
        model_dir = model_dir or ROOT / "models"
        self.model = CatBoostRegressor()
        self.model.load_model(str(model_dir / "model.cbm"))
        meta = json.loads((model_dir / "location_lookup.json").read_text())
        self.locations: dict[str, dict] = meta["locations"]
        self.lvi_latest: dict[str, float] = meta["lvi_latest"]
        self.lvi_period: str = meta["lvi_latest_period"]
        serving = model_dir / "serving_meta.json"
        self.interval_log = (
            json.loads(serving.read_text()).get("interval_log_q80", 0.25)
            if serving.exists()
            else 0.25
        )
        self.version = read_version()
        self.centroids = {
            d: {
                "lat": float(np.median([v["lat"] for v in locs.values()])),
                "lon": float(np.median([v["lon"] for v in locs.values()])),
            }
            for d, locs in self.locations.items()
        }

    # ------------------------------------------------------------------ helpers
    def sub_locations(self, district: str) -> list[str]:
        return sorted(self.locations.get(district, {}))

    def frame(self, item: HouseFeatures) -> tuple[pd.DataFrame, bool]:
        sub = item.sub_location.strip().lower()
        loc = self.locations.get(item.district, {}).get(sub)
        coords = loc or self.centroids[item.district]
        row = {
            "district": item.district,
            "sub_location": sub,
            "house_sqft": item.house_sqft,
            "land_perches": item.land_perches,
            "bedrooms": item.bedrooms,
            "bathrooms": item.bathrooms,
            "lat": coords["lat"],
            "lon": coords["lon"],
            "is_brand_new": int(item.is_brand_new),
            "is_luxury": int(item.is_luxury),
            "storeys": item.storeys,
            "is_furnished": int(item.is_furnished),
        }
        return pd.DataFrame([row])[FEATURES], loc is not None

    # ------------------------------------------------------------------ predict
    def predict(self, item: HouseFeatures) -> dict:
        df, known = self.frame(item)
        pool = Pool(df, cat_features=CATEGORICAL)
        log_real = float(self.model.predict(pool)[0])
        lvi = self.lvi_latest[item.district]
        price = math.exp(log_real) * lvi / 100.0
        shap_row = self.model.get_feature_importance(pool, type="ShapValues")[0][:-1]

        contributions = []
        merged: dict[str, float] = {}
        for feat, value in zip(FEATURES, shap_row, strict=True):
            key = "Location (coordinates)" if feat in ("lat", "lon") else LABELS[feat]
            merged[key] = merged.get(key, 0.0) + float(value)
        shown = {LABELS[f]: df.iloc[0][f] for f in FEATURES}
        shown["Location (coordinates)"] = f"{df.iloc[0]['lat']:.3f}, {df.iloc[0]['lon']:.3f}"
        for key, value in sorted(merged.items(), key=lambda kv: -abs(kv[1]))[:6]:
            contributions.append(
                {
                    "feature": key,
                    "value": str(shown[key]),
                    "effect_pct": round((math.exp(value) - 1) * 100, 1),
                }
            )

        band = math.exp(self.interval_log)
        return {
            "predicted_price_lkr": round(price, -3),
            "price_range_lkr": (round(price / band, -3), round(price * band, -3)),
            "price_per_sqft_lkr": round(price / item.house_sqft, 0),
            "lvi_period": self.lvi_period,
            "location_known": known,
            "top_factors": contributions,
            "features": {
                k: (v.item() if hasattr(v, "item") else v) for k, v in df.iloc[0].to_dict().items()
            },
        }
