"""FastAPI prediction service + Gradio UI (local / Docker; the public app is the Streamlit UI).

Routes
  GET  /health    service status + model version (git SHA of the release)
  GET  /version   model version only
  GET  /metadata  districts and known sub-locations (for clients)
  POST /predict   validated features -> price, range and SHAP factors
  POST /feedback  actual price for an earlier request_id (closes the monitoring loop)
  GET  /docs      OpenAPI docs
  /               Gradio web app for end users
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import gradio as gr
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app import telemetry
from app.predictor import Predictor, read_version
from app.schemas import Feedback, HouseFeatures, PredictionResponse

logging.basicConfig(level=logging.INFO, format="%(message)s")
events = logging.getLogger("events")
STATE: dict[str, Predictor] = {}
PROTECTED = ("/predict", "/feedback")


def predictor() -> Predictor:
    if "p" not in STATE:
        STATE["p"] = Predictor()
    return STATE["p"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    telemetry.check_config()
    predictor()
    yield


app = FastAPI(title="Western Province House Price API", version=read_version(), lifespan=lifespan)


@app.middleware("http")
async def api_key_and_metrics(request: Request, call_next):
    if request.url.path not in PROTECTED:
        return await call_next(request)
    start = time.perf_counter()
    expected = os.getenv("PREDICT_API_KEY")
    if expected and request.headers.get("X-API-Key") != expected:
        response = JSONResponse({"detail": "Unauthorized"}, status_code=401)
    else:
        response = await call_next(request)
    telemetry.deliver(
        {
            "event": "request",
            "event_id": str(uuid.uuid4()),
            "model_version": predictor().version,
            "path": request.url.path,
            "status": response.status_code,
            "source": "api",
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        }
    )
    return response


@app.get("/health")
def health() -> dict:
    p = predictor()
    return {
        "status": "healthy",
        "model_version": p.version,
        "lvi_period": p.lvi_period,
        "telemetry": telemetry.configured(),
    }


@app.get("/version")
def version() -> dict:
    return {"model_version": predictor().version}


@app.get("/metadata")
def metadata() -> dict:
    p = predictor()
    return {
        "districts": list(p.locations),
        "lvi_period": p.lvi_period,
        "sub_locations": {d: p.sub_locations(d) for d in p.locations},
    }


def run_prediction(item: HouseFeatures, source: str) -> dict:
    start = time.perf_counter()
    result = predictor().predict(item)
    latency = round((time.perf_counter() - start) * 1000, 2)
    request_id = str(uuid.uuid4())
    event = {
        "event": "prediction",
        "request_id": request_id,
        "model_version": predictor().version,
        "source": source,
        "predicted_price": result["predicted_price_lkr"],
        "latency_ms": latency,
        "location_known": result["location_known"],
        "features": result["features"],
    }
    events.info(json.dumps(event))
    telemetry.deliver(event)
    return {"request_id": request_id, "model_version": predictor().version, **result}


@app.post("/predict", response_model=PredictionResponse)
def predict(item: HouseFeatures) -> dict:
    return run_prediction(item, source="api")


def record_feedback(fb: Feedback) -> None:
    event = {"event": "feedback", "request_id": fb.request_id, "actual_price": fb.actual_price_lkr}
    events.info(json.dumps(event))
    if telemetry.configured() and not telemetry.deliver(event, wait=True):
        raise HTTPException(409, "Unknown request_id, conflicting label or dashboard offline")


@app.post("/feedback")
def feedback(fb: Feedback) -> dict:
    record_feedback(fb)
    return {"ok": True}


# ============================================================================ Gradio UI
def fmt_lkr(x: float) -> str:
    return f"Rs. {x / 1e6:,.2f} Mn"


def ui_predict(district, sub_location, sqft, perches, beds, baths, storeys, new, lux, furn):
    try:
        item = HouseFeatures(
            district=district,
            sub_location=sub_location or "unknown",
            house_sqft=sqft,
            land_perches=perches,
            bedrooms=int(beds),
            bathrooms=int(baths),
            storeys={"Not sure": 0, "Single": 1, "Two": 2, "Three+": 3}[storeys],
            is_brand_new=new,
            is_luxury=lux,
            is_furnished=furn,
        )
    except ValidationError as err:
        msg = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in err.errors())
        return f"### Invalid input\n{msg}", None, ""
    r = run_prediction(item, source="ui")
    lo, hi = r["price_range_lkr"]
    note = (
        ""
        if r["location_known"]
        else ("\n\n> Sub-location not in training data: district-level location used.")
    )
    headline = (
        f"## Estimated price: {fmt_lkr(r['predicted_price_lkr'])}\n"
        f"Likely range (80%): **{fmt_lkr(lo)} – {fmt_lkr(hi)}**  \n"
        f"≈ Rs. {r['price_per_sqft_lkr']:,.0f} per sqft · market index {r['lvi_period']} · "
        f"model `{r['model_version'][:8]}`{note}"
    )
    factors = [[f["feature"], f["value"], f"{f['effect_pct']:+.1f}%"] for f in r["top_factors"]]
    return headline, factors, r["request_id"]


def ui_feedback(request_id, actual_mn):
    if not request_id:
        return "Make a prediction first."
    try:
        record_feedback(Feedback(request_id=request_id, actual_price_lkr=float(actual_mn) * 1e6))
    except (ValidationError, ValueError, TypeError):
        return "Enter the actual price in millions (e.g. 32.5)."
    except HTTPException as err:
        return f"Not recorded: {err.detail}"
    return "Thank you – feedback recorded for model monitoring."


def build_ui() -> gr.Blocks:
    p = predictor()
    districts = list(p.locations)
    with gr.Blocks(title="Western Province House Price Estimator", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🏠 Western Province House Price Estimator\n"
            "CatBoost model trained on ikman.lk listings (Colombo, Gampaha, Kalutara), "
            "adjusted to today's market with the CBSL Land Valuation Indicator. "
            "Each estimate is explained with SHAP."
        )
        with gr.Row():
            with gr.Column():
                district = gr.Dropdown(districts, value="colombo", label="District")
                sub = gr.Dropdown(
                    p.sub_locations("colombo"),
                    value="maharagama",
                    label="Sub-location / town",
                    allow_custom_value=True,
                )
                sqft = gr.Number(1800, label="Floor area (sqft)", minimum=300, maximum=15000)
                perches = gr.Number(10, label="Land size (perches)", minimum=1.5, maximum=200)
                with gr.Row():
                    beds = gr.Slider(1, 10, 3, step=1, label="Bedrooms")
                    baths = gr.Slider(1, 10, 2, step=1, label="Bathrooms")
                storeys = gr.Radio(
                    ["Not sure", "Single", "Two", "Three+"], value="Two", label="Storeys"
                )
                with gr.Row():
                    new = gr.Checkbox(label="Brand new")
                    lux = gr.Checkbox(label="Luxury")
                    furn = gr.Checkbox(label="Furnished")
                go = gr.Button("Estimate price", variant="primary")
            with gr.Column():
                headline = gr.Markdown("Fill the form and press **Estimate price**.")
                factors = gr.Dataframe(
                    headers=["Factor", "Value", "Effect on price"],
                    label="Why this price? (SHAP, vs. average listing)",
                    interactive=False,
                )
                rid = gr.Textbox(label="Request ID", interactive=False)
                with gr.Accordion(
                    "Know the real sale price? Help us monitor the model", open=False
                ):
                    actual = gr.Number(label="Actual price (LKR millions)")
                    send = gr.Button("Submit feedback")
                    fb_out = gr.Markdown()
        district.change(lambda d: gr.update(choices=p.sub_locations(d), value=None), district, sub)
        go.click(
            ui_predict,
            [district, sub, sqft, perches, beds, baths, storeys, new, lux, furn],
            [headline, factors, rid],
        )
        send.click(ui_feedback, [rid, actual], fb_out)
        gr.Markdown("API: [`/docs`](/docs) · health: [`/health`](/health)")
    return demo


if os.getenv("DISABLE_UI") != "1":
    app = gr.mount_gradio_app(app, build_ui(), path="/")
