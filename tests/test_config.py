from src.config import load_params
from src.data import FEATURES


def test_params_load():
    p = load_params()
    assert set(p) >= {"data", "features", "model", "gate", "monitoring", "registry"}


def test_split_fraction_valid():
    assert 0 < load_params()["data"]["eval_frac"] < 0.5


def test_feature_contract_matches_params():
    f = load_params()["features"]
    assert f["categorical"] + f["numeric"] == FEATURES
    assert "price_lkr" not in FEATURES  # no target leakage
