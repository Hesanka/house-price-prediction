import pandas as pd

from monitoring.drift_check import check, psi
from monitoring.export import to_labelled
from tests.conftest import synthetic_listings

CFG = {"drift_p_value": 0.05}


def test_no_drift_on_same_distribution():
    ref, cur = synthetic_listings(800, seed=1), synthetic_listings(800, seed=2)
    assert check(ref, cur, CFG)["drift_share"] < 0.3


def test_drift_detected_when_houses_get_bigger():
    ref = synthetic_listings(800, seed=1)
    cur = synthetic_listings(800, seed=2)
    cur["house_sqft"] *= 2
    cur["land_perches"] *= 3
    out = check(ref, cur, CFG)
    assert {"house_sqft", "land_perches"} <= set(out["drifted_features"])
    assert psi(ref["house_sqft"].to_numpy(), cur["house_sqft"].to_numpy()) > 0.2


def test_labelled_export_keeps_only_feedback_rows():
    df = synthetic_listings(4)
    df["request_id"] = ["a", "b", "c", "d"]
    df["created_at"] = pd.Timestamp("2026-01-01", tz="UTC")
    df["actual_price"] = [1e7, None, 2e7, None]
    out = to_labelled(df)
    assert list(out["request_id"]) == ["a", "c"] and (out["price_lkr"] > 0).all()
