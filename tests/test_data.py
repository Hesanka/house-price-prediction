import numpy as np
import pandas as pd

from src.data import add_target, clean, clean_description, load_lvi, storeys_from_text
from src.metrics import regression_metrics


def raw_rows():
    return pd.DataFrame(
        {
            "district": ["Colombo", "gampaha", "kandy", "colombo", "colombo"],
            "sub_location": ["Maharagama", "negombo", "kandy", "nugegoda", "nugegoda"],
            "price_lkr": [30e6, 25e6, 20e6, 50, 40e6],  # row 4: price error
            "house_sqft": [1800, 1500, 1200, 2000, 2200],
            "land_sqft": [2722.5, 2722.5, 2722.5, 2722.5, 2722.5],
            "bedrooms": [3, 3, 3, 4, 4],
            "bathrooms": [2, 2, 2, 3, 3],
            "lat": [6.84, 7.2, 7.3, 6.87, 6.87],
            "lon": [79.92, 79.84, 80.6, 79.89, 79.89],
            "posted_date": ["2023-01-05", "2022-10-01", "2023-01-01", "2023-02-01", "2025-12-20"],
            "description": [
                "Brand new two storey luxury house",
                "single storey",
                "",
                "",
                "Fully furnished house. For sale by Luxury Homes",
            ],
            "dup_key_strict": ["a", "b", "c", "d", "e"],
        }
    )


def test_clean_applies_contract():
    df = clean(raw_rows())
    assert set(df["district"]) <= {"colombo", "gampaha", "kalutara"}  # kandy dropped
    assert df["price_lkr"].min() >= 2e6  # price error dropped
    assert len(df) == 3
    row = df[df["sub_location"] == "maharagama"].iloc[0]
    assert row["is_brand_new"] == 1 and row["is_luxury"] == 1 and row["storeys"] == 2
    assert abs(row["land_perches"] - 10) < 0.01


def test_boilerplate_removed_before_keyword_flags():
    assert "luxury" not in clean_description("Nice house. For sale by Luxury Homes")
    df = clean(raw_rows())
    furnished = df[df["posted_date"].dt.year == 2025].iloc[0]
    assert furnished["is_furnished"] == 1 and furnished["is_luxury"] == 0


def test_storeys_parser():
    assert storeys_from_text("three storey house") == 3
    assert storeys_from_text("2-story house") == 2
    assert storeys_from_text("single story") == 1
    assert storeys_from_text("nice house") == 0


def test_target_is_lvi_deflated():
    lvi = load_lvi()
    df = add_target(clean(raw_rows()), lvi)
    row = df[df["sub_location"] == "maharagama"].iloc[0]  # Colombo 2023 H1 -> 215
    assert row["lvi"] == lvi[("colombo", "2023H1")]
    assert np.isclose(np.exp(row["log_real_price"]) * row["lvi"] / 100, row["price_lkr"])
    late = df[df["posted_date"].dt.year == 2025].iloc[0]  # 2025 H2
    assert late["lvi"] == lvi[("colombo", "2025H2")]


def test_metrics_perfect_prediction():
    m = regression_metrics([1e7, 2e7, 3e7], [1e7, 2e7, 3e7])
    assert m["mape"] == 0 and m["r2"] == 1 and m["within_10pct"] == 1
