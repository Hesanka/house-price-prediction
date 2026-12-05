---
title: Western Province House Price Estimator
emoji: 🏠
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: CatBoost + SHAP house prices for Colombo, Gampaha, Kalutara
---

# Western Province House Price Estimator

CatBoost model trained on ikman.lk house listings (2022-2023, validated on Dec 2025 - Jan 2026)
for Colombo, Gampaha and Kalutara districts. Prices are adjusted to the current market with the
Central Bank of Sri Lanka Land Valuation Indicator. Each estimate is explained with SHAP.

* Web app: this page
* API docs: `/docs` - `POST /predict`, `POST /feedback`, `GET /health`
* Source, data card and MLOps pipeline: see the GitHub repository linked in the README.

This Space is a deployment mirror; it is updated automatically by GitHub Actions.
