# Remaining work checklist

Tick items as you go. ⏱ = rough time. 🤖 = Claude can do it in the session.
Commit messages are given where a step changes the repo.

## A. Accounts and secrets (⏱ 15 min)
- [ ] DagsHub repo connected to the GitHub repo; access token created
- [ ] Hugging Face write token created
- [ ] Neon project created; pooled connection string copied
- [ ] Two random secrets generated: `TELEMETRY_TOKEN`, `PREDICT_API_KEY`
- [ ] `.env` filled from `.env.example` and loaded in the terminal (see runbook §0)

## B. Data and experiments on DagsHub (⏱ 25 min) - screenshot items 1-2
- [ ] Set DVC remote + local auth (runbook §2), then `uv run dvc push`
- [ ] Check DagsHub shows the data files (Files tab, DVC icon)
- [ ] Re-run experiments with DagsHub env set: `uv run python -m src.experiments`
- [ ] Re-run training on DagsHub MLflow: `uv run dvc repro -f train evaluate`
- [ ] `uv run dvc push`; check DagsHub → Experiments shows runs + SHAP artifacts
- [ ] Commit: `git add .dvc/config dvc.lock reports; git commit -m "chore(dvc): connect DagsHub remote and log runs to DagsHub MLflow"`; push

## C. Add the Oct-Dec 2026 listings (`data/raw/ikman_western_houses.csv`) - done in code
- [x] `src/ingest.py` converts the raw ikman format; 18 ads overlapping the 2025 scrape dropped
- [x] Prepare stage writes `data/prepared/recent.csv` (1,167 rows); evaluate reports `recent` metrics
- [x] Replayer `--mode recent`; dashboard column "Oct-Dec 2026"; tests, data card, README updated
- [ ] Commit (command below) and `uv run dvc push` once the DagsHub remote is set

```powershell
git add src/ingest.py src/data.py src/evaluate.py params.yaml dvc.yaml dvc.lock data/raw/ikman_western_houses.csv.dvc tests/test_ingest.py replayer monitoring scripts dashboard/app/page.tsx reports data/DATA_CARD.md README.md docs; git commit -m "feat(data): ingest Oct-Dec 2026 ikman listings as a second out-of-time test and replay batch"
```

## D. Deploy (⏱ 40 min) - screenshot items 3-6
- [ ] Neon SQL editor: run `dashboard/schema.sql`
- [ ] Vercel: import repo, Root Directory `dashboard`; env vars `DATABASE_URL`,
      `TELEMETRY_TOKEN`, `HF_SPACE_URL`, `GITHUB_REPO_URL`, `DAGSHUB_REPO_URL`; deploy
- [ ] Check `https://<app>.vercel.app` loads (N/A values are fine) and that
      `POST /api/events` without a token returns 401
- [ ] First Space deploy from a clean, pushed commit:
      `uv run python scripts/deploy_space.py --repo $env:HF_SPACE_REPO --url $env:HF_SPACE_URL`
- [ ] Space Settings → secrets: `TELEMETRY_URL=https://<app>.vercel.app/api/events`,
      `TELEMETRY_TOKEN`, (optional) `PREDICT_API_KEY` → restart the Space
- [ ] `uv run python scripts/check_live.py`
- [ ] `$env:ALLOW_FIRST_MODEL="1"; uv run python -m src.gate` then `uv run python -m src.registry promote`
- [ ] `uv run python scripts/publish_snapshot.py release` → dashboard shows metrics + SHAP
- [ ] Make one prediction in the Space UI → it appears under "Recent predictions"
- [ ] Publish dataset: `uv run python scripts/publish_dataset.py --repo <hf-user>/western-province-house-prices`
- [ ] Fill real links in README (Space, Vercel, HF dataset, DagsHub);
      commit `docs: add live deployment and dataset links`; push

## E. GitHub Actions (⏱ 20 min) - screenshot item 7
- [ ] Actions variables: `DAGSHUB_OWNER`, `DAGSHUB_REPO`, `HF_SPACE_REPO`, `HF_SPACE_URL`, `ALLOW_FIRST_MODEL=0`
      (champion already promoted in D, so `0` is correct)
- [ ] Actions secrets: `DAGSHUB_TOKEN`, `HF_TOKEN`, `PREDICT_API_KEY`, `DATABASE_URL`
- [ ] Settings → Environments → `production`; Actions → General → allow Actions to create PRs
- [ ] Run CD manually (Actions → CD → Run workflow) → build, deploy, promote all green
- [ ] Open a small PR (e.g. README typo) → CI green + gate comment on the PR → merge

## F. Production simulation and retraining drill (⏱ 30 min)
- [ ] `uv run python replayer/replay.py $env:HF_SPACE_URL --mode normal --rows 50 --no-feedback`
- [ ] `uv run python replayer/replay.py $env:HF_SPACE_URL --mode bug --rows 30 --no-feedback` → 422s on dashboard
- [ ] `uv run python replayer/replay.py $env:HF_SPACE_URL --mode future --rows 300` (2025-26 + feedback)
- [ ] `uv run python replayer/replay.py $env:HF_SPACE_URL --mode recent --rows 300` (Oct-Dec 2026 + feedback)
- [ ] Actions → Monitor → Run workflow → drift snapshot on dashboard
- [ ] Actions → Retrain → Run workflow → review PR with gate report → merge → CD redeploys
- [ ] Dashboard shows the new version, live MAPE, drift table, history

## G. Evidence for the report (⏱ 15 min)
- [ ] Screenshots: Space UI with SHAP factors, `/docs`, dashboard (all sections), DagsHub
      data + experiments, MLflow registry `@champion`, Actions runs, retrain PR, HF dataset page
- [ ] Copy `reports/figures/*.png` (SHAP summary, bar, dependence, waterfall, pred vs actual)

## H. Deliverables (⏱ 2-3 h)
- [ ] Report (🤖 can draft): problem + relevance to Sri Lanka; dataset (source, size,
      columns, limitations, link); preprocessing; model selection, baselines, Optuna tuning;
      results (eval + out-of-time + per district + SHAP); app and deployment (architecture,
      MLOps loop); limitations + future work; all links; citations (ikman.lk, CBSL, libraries)
- [ ] Slides PDF for a 5-minute talk (🤖 can draft): problem → data → model + results →
      SHAP → live demo → MLOps → limitations (about 7-8 slides)
- [ ] Source ZIP: `git archive --format=zip -o western-house-price-src.zip HEAD`
- [ ] Final check: every link works logged out / in a private window; Space awake
- [ ] Submit on Moodle: report, ZIP, slides PDF (+ links in the report)

## Before the presentation
- [ ] Open the Space ~5 min before so it is awake (free Spaces sleep)
- [ ] Rehearse the demo: one prediction, explain the SHAP factors, show the dashboard
