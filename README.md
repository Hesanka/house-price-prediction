# 🏠 Western Province House Price Prediction (Sri Lanka) - with an end-to-end MLOps workflow

Predicts the asking price of a house in **Colombo, Gampaha or Kalutara** from its size, land,
rooms and location, explains every estimate with **SHAP**, and runs as a monitored service:

| | Link |
|---|---|
| Live app (Streamlit Community Cloud) | `https://house-price-prediction-dxfxhtfjebs9w6appnfmh2p.streamlit.app` (sleeps when idle: click "wake up", ~1 min) |
| Production model (HF model repo, `main` + one tag per release) | `https://huggingface.co/Hesanka/western-house-price-model` |
| Monitoring dashboard (Vercel) | `https://house-price-prediction-green-nine.vercel.app` |
| Dataset + data card (HF Datasets) | `https://huggingface.co/datasets/Hesanka/western-province-house-prices` |
| Data & experiments (DagsHub: DVC + MLflow) | `https://dagshub.com/Hesanka/house-price-prediction` |

## Why
House prices in the Western Province moved sharply after the 2022 economic crisis, and
listing prices on ikman.lk vary widely for similar houses. A transparent estimator helps buyers,
sellers and valuers sanity-check a price and see *which* attributes drive it.

## Approach
* **Data**: ~59k scraped ikman.lk house ads (Sep 2022 - Apr 2023, Nov 2025 - Jan 2026 and
  Oct - Dec 2026) → 27.8k clean, de-duplicated listings. See [`data/DATA_CARD.md`](data/DATA_CARD.md).
* **Inflation-aware target**: prices are deflated with the **CBSL Land Valuation Indicator** of
  the district and half-year (`log(price × 100 / LVI)`), and re-inflated with the latest LVI at
  prediction time - so a model trained on 2022-23 can price houses today.
* **Features**: district, sub-location (CatBoost native categorical), floor area, land perches,
  bedrooms, bathrooms, town coordinates, and description keywords (brand new, luxury,
  storeys, furnished).
* **Models**: Linear Regression and Decision Tree baselines vs LightGBM, XGBoost and
  **CatBoost** (selected), tuned with **Optuna** (TPE, early stopping on an inner split).
* **Validation**: random 20% hold-out of 2022-23 **and** two out-of-time tests: Nov 2025 - Jan 2026
  and Oct - Dec 2026 (the newest listings, also used to simulate production traffic).
* **Explainability**: SHAP beeswarm / bar / dependence / waterfall plots (`reports/figures`)
  and per-prediction SHAP factors in the app.

## Results
| Model | Role | Eval MAPE | Eval median APE | Eval R² (log) | Within ±20% | Out-of-time MAPE (2025-26) | Out-of-time R² (log) |
|---|---|---|---|---|---|---|---|
| **CatBoost (Optuna-tuned)** | **selected** | **0.267** | **0.177** | **0.837** | **54.6%** | **0.342** | **0.778** |
| CatBoost (default params) | ensemble | 0.268 | 0.180 | 0.836 | 54.3% | 0.344 | 0.778 |
| LightGBM | ensemble | 0.265 | 0.172 | 0.834 | 55.8% | 0.356 | 0.764 |
| Linear Regression | baseline | 0.363 | 0.235 | 0.732 | 44.0% | 0.390 | 0.715 |
| Decision Tree | baseline | 0.334 | 0.213 | 0.755 | 47.6% | 0.408 | 0.685 |
| XGBoost | ensemble | 0.267 | 0.164 | 0.828 | 57.5% | 0.481 | 0.638 |

**Newest data (Oct - Dec 2026, 1,167 listings, never seen in training):** MAPE 0.323,
median APE 0.238, within ±20% 41.6%, R² (log) 0.713.
By district: Colombo 0.267, Gampaha 0.362,
Kalutara 0.340 MAPE - the drop outside Colombo reflects the Colombo-heavy training data.

CatBoost was selected because it generalises best to the **out-of-time** 2025-26 market
(lowest MAPE and highest R² there), handles the high-cardinality `sub_location` natively with
ordered target statistics (no leakage from one-hot/target encoding), and gives exact TreeSHAP
values. Tuning: Optuna TPE over learning rate, depth, L2, random strength, bagging temperature,
border count and one-hot size, early stopping on a 15% slice of the training split (the eval
split is never used for tuning). Listing prices are noisy (asking prices, duplicate agents,
missing condition data), so a ~18% median error is in line with similar property datasets.

Global SHAP importance: floor area > bathrooms > sub-location > land size > longitude >
bedrooms. See `reports/figures/shap_summary.png`.

![SHAP summary](reports/figures/shap_summary.png)

## MLOps architecture
```
GitHub (code, CI/CD/CT) ──► DagsHub (DVC data + MLflow runs/registry)
   │ push main                         ▲ dvc push / mlflow log
   ▼                                   │
GitHub Actions ── gate ──► Hugging Face model repo (model.cbm + release.json, tag = git SHA)
   │                                    │ loaded (re-checked every 5 min)
   │                         Streamlit Community Cloud app (UI + SHAP); FastAPI runs locally/Docker
   ▲  monitor / retrain                 │ prediction, feedback, request events (HTTPS)
   │                                    ▼
   └──── Neon Postgres ◄──── Vercel Next.js dashboard (/api/events + health/metrics UI)
```
Full step-by-step runbook: [`docs/MLOPS_STEPS.md`](docs/MLOPS_STEPS.md).

## Repository layout
```
src/          data prep, experiments, tuning, training, evaluation (SHAP), gate, registry
app/          FastAPI service + Gradio UI + telemetry
monitoring/   export from Neon, drift check (KS / chi-square), live metrics
replayer/     production traffic simulator (normal / future / recent / bug modes)
scripts/      release (HF model + smoke test), publish dataset, snapshots, live check
ui/           public Streamlit app (+ its requirements.txt for Streamlit Cloud)
dashboard/    Next.js monitoring dashboard for Vercel (+ schema.sql for Neon)
deploy/       serving requirements for the FastAPI Docker image (Dockerfile at the repo root)
reports/      metrics, experiment table, tuned params, SHAP figures
dvc.yaml      prepare → train → evaluate pipeline   params.yaml  all settings
```

## Run locally (Windows PowerShell or any shell)
```powershell
uv sync                                   # or: pip install -r requirements.txt
uv run dvc pull                           # data + model from DagsHub (needs credentials)
uv run dvc repro                          # prepare -> train -> evaluate
uv run pytest -q
uv run uvicorn app.main:app --port 7860   # open http://localhost:7860
```
API example:
```powershell
curl.exe -X POST http://localhost:7860/predict -H "Content-Type: application/json" -d '{\"district\":\"colombo\",\"sub_location\":\"maharagama\",\"house_sqft\":1800,\"land_perches\":10,\"bedrooms\":3,\"bathrooms\":2,\"storeys\":2}'
```

## Limitations
Asking prices (not sale prices); Colombo-heavy data; town-level location only; noisy keyword
flags; LVI is a land index used as a house-price deflator; 2.5-year gap in the data.

## Acknowledgements
ikman.lk public listings; Central Bank of Sri Lanka LVI; CatBoost, SHAP, Optuna, MLflow,
DVC, DagsHub, Hugging Face, Vercel, Neon. MLOps workflow adapted from the CM3720 MLOps workshop.

## Happy coding
