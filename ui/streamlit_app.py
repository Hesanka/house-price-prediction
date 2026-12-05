"""Western Province house price estimator - public web app (Streamlit Community Cloud).

The model is not stored in Git: the app loads the current release from the Hugging Face model
repo (HF_MODEL_REPO). It checks the repo every 5 minutes, so a new release published by CD is
picked up without redeploying the app. Every prediction, validation error and price feedback is
sent to the Vercel dashboard (TELEMETRY_URL / TELEMETRY_TOKEN), which feeds monitoring and
retraining.

Local run:  uv run --with streamlit streamlit run ui/streamlit_app.py
Secrets (Streamlit Cloud -> App settings -> Secrets, TOML):
  HF_MODEL_REPO = "<hf-user>/western-house-price-model"
  TELEMETRY_URL = "https://<dashboard>.vercel.app/api/events"
  TELEMETRY_TOKEN = "..."
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> `app` package

st.set_page_config(page_title="Western Province House Price Estimator", page_icon="🏠")

# Streamlit secrets -> environment, so app.telemetry and the loader read them like elsewhere.
try:
    for key in ("HF_MODEL_REPO", "TELEMETRY_URL", "TELEMETRY_TOKEN"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except FileNotFoundError:  # no secrets file locally
    pass

from app import telemetry  # noqa: E402
from app.fetch_model import latest_revision, load_predictor  # noqa: E402
from app.schemas import HouseFeatures  # noqa: E402

REPO = os.getenv("HF_MODEL_REPO")
STOREYS = {"Not sure": 0, "Single": 1, "Two": 2, "Three+": 3}


@st.cache_data(ttl=300, show_spinner=False)
def current_revision(repo: str) -> str:
    return latest_revision(repo)


@st.cache_resource(show_spinner="Loading the model from Hugging Face...", max_entries=2)
def get_predictor(repo: str | None, revision: str):
    return load_predictor(repo, revision)


def predictor():
    if not REPO:
        return get_predictor(None, "local")
    return get_predictor(REPO, current_revision(REPO))


def send_request_event(version: str, status: int, latency_ms: float) -> None:
    telemetry.deliver(
        {
            "event": "request",
            "event_id": str(uuid.uuid4()),
            "model_version": version,
            "path": "/predict",
            "status": status,
            "source": "ui",
            "latency_ms": round(latency_ms, 2),
        }
    )


def fmt(x: float) -> str:
    return f"Rs. {x / 1e6:,.2f} Mn"


p = predictor()
st.title("🏠 Western Province House Price Estimator")
st.caption(
    "CatBoost model trained on ikman.lk listings (Colombo, Gampaha, Kalutara), adjusted to "
    "today's market with the CBSL Land Valuation Indicator. Every estimate is explained with SHAP."
)

# District sits outside the form so the town list updates as soon as it changes.
c1, c2 = st.columns(2)
district = c1.selectbox("District", list(p.locations), index=0)
known = p.sub_locations(district)
with st.form("house"):
    sub = st.selectbox(
        "Sub-location / town",
        known,
        index=known.index("maharagama") if "maharagama" in known else 0,
        accept_new_options=True,
        help="Pick a town, or type one that is not listed.",
    )
    c1, c2 = st.columns(2)
    sqft = c1.number_input("Floor area (sqft)", value=1800.0, step=50.0)
    perches = c2.number_input("Land size (perches)", value=10.0, step=0.5)
    c1, c2, c3 = st.columns(3)
    beds = c1.number_input("Bedrooms", value=3, step=1)
    baths = c2.number_input("Bathrooms", value=2, step=1)
    storeys = c3.selectbox("Storeys", list(STOREYS), index=2)
    c1, c2, c3 = st.columns(3)
    new = c1.checkbox("Brand new")
    lux = c2.checkbox("Luxury")
    furn = c3.checkbox("Furnished")
    submitted = st.form_submit_button("Estimate price", type="primary")

if submitted:
    start = time.perf_counter()
    try:
        item = HouseFeatures(
            district=district,
            sub_location=sub or "unknown",
            house_sqft=sqft,
            land_perches=perches,
            bedrooms=int(beds),
            bathrooms=int(baths),
            storeys=STOREYS[storeys],
            is_brand_new=new,
            is_luxury=lux,
            is_furnished=furn,
        )
    except ValidationError as err:
        send_request_event(p.version, 422, (time.perf_counter() - start) * 1000)
        st.session_state.pop("result", None)
        st.error("Invalid input: " + "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in err.errors()))
    else:
        result = p.predict(item)
        latency = round((time.perf_counter() - start) * 1000, 2)
        request_id = str(uuid.uuid4())
        telemetry.deliver(
            {
                "event": "prediction",
                "request_id": request_id,
                "model_version": p.version,
                "source": "ui",
                "predicted_price": result["predicted_price_lkr"],
                "latency_ms": latency,
                "location_known": result["location_known"],
                "features": result["features"],
            }
        )
        send_request_event(p.version, 200, latency)
        st.session_state["result"] = {**result, "request_id": request_id}
        st.session_state.pop("feedback_done", None)

r = st.session_state.get("result")
if r:
    lo, hi = r["price_range_lkr"]
    st.metric("Estimated price", fmt(r["predicted_price_lkr"]))
    st.write(
        f"Likely range (80%): **{fmt(lo)} – {fmt(hi)}** · ≈ Rs. {r['price_per_sqft_lkr']:,.0f} "
        f"per sqft · market index {r['lvi_period']}"
    )
    if not r["location_known"]:
        st.info("This sub-location is not in the training data: district-level location used.")

    st.subheader("Why this price? (SHAP)")
    st.caption("Effect of each attribute compared with an average listing.")
    factors = pd.DataFrame(r["top_factors"]).rename(
        columns={"feature": "Factor", "value": "Value", "effect_pct": "Effect on price (%)"}
    )
    st.bar_chart(factors.set_index("Factor")["Effect on price (%)"], horizontal=True)
    st.dataframe(factors, hide_index=True, width="stretch")

    with st.expander("Know the real sale price? Help us monitor the model"):
        with st.form("feedback"):
            actual = st.number_input("Actual price (LKR millions)", min_value=0.0, step=0.5)
            sent = st.form_submit_button("Submit feedback")
        if sent:
            if actual <= 0:
                st.warning("Enter the actual price in millions (e.g. 32.5).")
            elif not telemetry.configured():
                st.warning("Feedback is not recorded in this local run (telemetry is off).")
            elif telemetry.deliver(
                {
                    "event": "feedback",
                    "request_id": r["request_id"],
                    "actual_price": actual * 1e6,
                },
                wait=True,
            ):
                st.session_state["feedback_done"] = True
            else:
                st.error("Not recorded: unknown request, conflicting label or dashboard offline.")
        if st.session_state.get("feedback_done"):
            st.success("Thank you – feedback recorded for model monitoring.")

st.divider()
st.caption(
    f"Model version `{p.version[:8]}` · market index {p.lvi_period} · "
    f"telemetry {'on' if telemetry.configured() else 'off'}"
)
