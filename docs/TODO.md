# Remaining work checklist

Tick items as you go. ⏱ = rough time. 🤖 = Claude can do it in the session.
Commit messages are given where a step changes the repo.

## A. Accounts and secrets (⏱ 15 min)
- [x] DagsHub repo connected to the GitHub repo; access token created
- [ ] Hugging Face write token created (free account is enough)
- [ ] Streamlit Community Cloud account (sign in with GitHub, free, no card)
- [x] Neon project created; pooled connection string copied
- [x] Two random secrets generated: `TELEMETRY_TOKEN`, `PREDICT_API_KEY`
- [ ] `.env` filled from `.env.example` (incl. `HF_TOKEN`, `HF_MODEL_REPO`,
      `TELEMETRY_URL`, `TELEMETRY_TOKEN`) and loaded in the terminal (runbook §0)

## B. Data and experiments on DagsHub - done
- [x] DVC remote + `dvc push`; data visible on DagsHub
- [x] Experiments + training logged to DagsHub MLflow; reports committed

## C. Add the Oct-Dec 2026 listings - done
- [x] `src/ingest.py`, `recent` split and metrics, replayer `--mode recent`, dashboard column

## D. Deploy (⏱ 40 min) - model on Hugging Face, app on Streamlit Cloud (runbook §7)
- [x] Neon SQL editor: run `dashboard/schema.sql`
- [x] Vercel: import repo, Root Directory `dashboard`, env vars; `POST /api/events` → 401
- [ ] `.env`: `HF_TOKEN`, `HF_MODEL_REPO=<hf-user>/western-house-price-model`; reload it
- [ ] Gate: `$env:ALLOW_FIRST_MODEL="1"; uv run python -m src.gate; Remove-Item env:ALLOW_FIRST_MODEL`
- [ ] Commit + push, then release: `uv run python scripts/deploy.py` → model page on Hugging Face
- [ ] `uv run python scripts/check_live.py`; `uv run python -m src.registry promote`
- [ ] `uv run python scripts/publish_snapshot.py release` → dashboard shows metrics + SHAP
- [ ] Streamlit Cloud: Create app → repo, `main`, `ui/streamlit_app.py`; Python 3.12; secrets
      `HF_MODEL_REPO`, `TELEMETRY_URL`, `TELEMETRY_TOKEN` → Deploy
- [ ] Vercel env: add `HF_MODEL_REPO` and `APP_URL=https://<app>.streamlit.app`
      (remove `HF_SPACE_URL` / `SERVICE_URL`) → Redeploy
- [ ] Make one estimate in the Streamlit app → it appears under "Recent predictions"
- [ ] Publish dataset: `uv run python scripts/publish_dataset.py --repo <hf-user>/western-province-house-prices`
- [ ] Fill real links in README (Streamlit app, HF model, Vercel, HF dataset, DagsHub);
      commit `docs: add live deployment and dataset links`; push

## E. GitHub Actions (⏱ 20 min)
- [ ] Actions variables: `DAGSHUB_OWNER`, `DAGSHUB_REPO=house-price-prediction`, `HF_MODEL_REPO`,
      `ALLOW_FIRST_MODEL=0` (champion already promoted in D)
- [ ] Actions secrets: `DAGSHUB_TOKEN`, `HF_TOKEN`, `DATABASE_URL`
- [ ] Settings → Environments → `production`; Actions → General → allow Actions to create PRs
- [ ] Run CD manually (Actions → CD → Run workflow) → build, deploy, promote all green
- [ ] Open a small PR (e.g. README typo) → CI green + gate comment on the PR → merge
## F. Production simulation and retraining drill (⏱ 30 min)
- [ ] `uv run python replayer/replay.py --mode normal --rows 50 --no-feedback`
- [ ] `uv run python replayer/replay.py --mode bug --rows 30 --no-feedback` → 422s on dashboard
- [ ] `uv run python replayer/replay.py --mode future --rows 300` (2025-26 + feedback)
- [ ] `uv run python replayer/replay.py --mode recent --rows 300` (Oct-Dec 2026 + feedback)
- [ ] Actions → Monitor → Run workflow → drift snapshot on dashboard
- [ ] Actions → Retrain → Run workflow → review PR with gate report → merge → CD redeploys
- [ ] Dashboard shows the new version, live MAPE, drift table, history

## G. Evidence for the report (⏱ 15 min)
- [ ] Screenshots: app UI with SHAP factors, dashboard (all sections), DagsHub
      data + experiments, MLflow registry `@champion`, Actions runs, retrain PR, HF model + dataset pages, Streamlit app
- [ ] Copy `reports/figures/*.png` (SHAP summary, bar, dependence, waterfall, pred vs actual)

## H. Deliverables (⏱ 2-3 h)
- [ ] Report (🤖 can draft): problem + relevance to Sri Lanka; dataset (source, size,
      columns, limitations, link); preprocessing; model selection, baselines, Optuna tuning;
      results (eval + out-of-time + per district + SHAP); app and deployment (architecture,
      MLOps loop); limitations + future work; all links; citations (ikman.lk, CBSL, libraries)
- [ ] Slides PDF for a 5-minute talk (🤖 can draft): problem → data → model + results →
      SHAP → live demo → MLOps → limitations (about 7-8 slides)
- [ ] Source ZIP: `git archive --format=zip -o western-house-price-src.zip HEAD`
- [ ] Final check: every link works logged out / in a private window; Streamlit app awake
- [ ] Submit on Moodle: report, ZIP, slides PDF (+ links in the report)

## Before the presentation
- [ ] Open the Streamlit app ~5 min before so it is awake (click "wake up" if asked)
- [ ] Rehearse the demo: one prediction, explain the SHAP factors, show the dashboard
