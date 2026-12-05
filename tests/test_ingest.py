import pandas as pd

from src.data import add_target, clean, fill_coordinates, load_lvi
from src.ingest import load_raw_ikman, parse_posted

LOOKUP = {
    "colombo": {"maharagama": {"lat": 6.85, "lon": 79.92, "n": 9}},
    "kalutara": {"panadura": {"lat": 6.71, "lon": 79.90, "n": 9}},
}


def test_parse_posted_assumes_scrape_year_and_rolls_back():
    out = parse_posted(pd.Series(["05 Dec 3:40 pm", "28 Dec 9:00 am"]), "2027-01-10")
    assert out.iloc[0].year == 2026 and out.iloc[0].month == 12  # Dec seen in Jan -> last year
    assert str(out.dt.tz) == "UTC"


def test_raw_ikman_to_clean_schema(tmp_path):
    raw = pd.DataFrame(
        {
            "source": "ikman.lk",
            "listing_url": ["u1", "u2", "u3"],
            "title": ["a", "b", "c"],
            "price_lkr": [30e6, 25e6, 40e6],
            "bedrooms": [3, 4, 3],
            "bathrooms": [2, 3, 2],
            "house_sqft": [1800, 2200, 1500],
            "land_perches": [10, 8, 12],
            "posted_on_text": ["21 Nov 11:56 am", "04 Dec 1:09 pm", "05 Dec 3:40 pm"],
            "sublocation": ["Maharagama,", "Panadura,", "Gonapola,"],
            "district": ["Colombo", "Kalutara", "Kalutara"],
            "description_raw": ["Brand new two storey house", "Luxury house", "nice"],
            "address": [None, None, None],
        }
    )
    old = pd.DataFrame({"listing_url": ["u2"]})
    raw.to_csv(tmp_path / "new.csv", index=False)
    old.to_csv(tmp_path / "old.csv", index=False)

    df = load_raw_ikman(str(tmp_path / "new.csv"), "2026-12-05", [str(tmp_path / "old.csv")])
    assert list(df["listing_url"]) == ["u1", "u3"]  # overlap with old scrape removed
    assert df["sub_location"].tolist() == ["maharagama", "gonapola"]
    assert (df["posted_date"].dt.year == 2026).all()

    prepared = fill_coordinates(add_target(clean(df), load_lvi()), LOOKUP)
    assert prepared["lat"].notna().all()  # unseen town -> centroid
    row = prepared[prepared["sub_location"] == "maharagama"].iloc[0]
    assert row["is_brand_new"] == 1 and row["storeys"] == 2
    assert abs(row["land_perches"] - 10) < 0.01
