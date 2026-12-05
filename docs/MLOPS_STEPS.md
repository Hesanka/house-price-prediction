# MLOps runbook - adapted to GitHub + DagsHub + Hugging Face + Vercel

The workshop handbook used GitHub, DagsHub, Hugging Face (two Spaces), Vercel and Neon. This
project keeps that chain but simplifies it for an individual assignment:

| Workshop (handbook) | This project |
|---|---|
| Bank-marketing classifier, PR-AUC | House-price regressor, MAPE / R² (log) |
| `download` stage from UCI | ikman.lk listings + CBSL LVI tracked with **DVC on DagsHub** |
| Pandera contract | Contract in `src/data.py` (bounds, districts) + Pydantic in `app/schemas.py` |
| Logistic / XGBoost / CatBoost | Linear Reg. & Decision Tree baselines vs LightGBM / XGBoost / **CatBoost** (+ Optuna) |
| SHAP summary plot | SHAP beeswarm, bar, dependence, waterfall + per-prediction SHAP factors in the app |
| Staging + production HF Spaces | HF **model repo** (production artifact, tagged releases) + public **Streamlit Community Cloud** app (free; HF Docker/Gradio Spaces now need PRO) |
| FastAPI only | FastAPI API + Gradio UI (local / Docker) **and** the public Streamlit UI |
| Evidently drift | KS / chi-square drift check (`monitoring/drift_check.py`, scipy) |
| Vercel + Neon dashboard | Same: Next.js dashboard + `/api/events` intake, Neon Postgres |
| Retrain on labelled outcomes | Retrain on **actual prices** submitted via `/feedback` or the UI |

Windows PowerShell commands are shown; in CI the same commands run on Ubuntu via the Makefile.
Never commit `.env`, `.dvc/config.local` or tokens.

---

## 0. Accounts and tokens (once)

1. **GitHub**: public repo `western-house-price` (this folder, branch `main`).
2. **DagsHub**: *Create → New repository → Connect a repository → GitHub* and pick the repo.
   Settings → Tokens → create an access token.
3. **Hugging Face**: Settings → Access Tokens → *Write* token. The deploy script creates the
   model repo automatically.
4. **Streamlit Community Cloud**: sign in with GitHub at share.streamlit.io (free, set up in §7).
5. **Neon**: create a project (free), copy the *pooled* connection string. Open the SQL editor
   and run `dashboard/schema.sql`.
6. **Vercel**: *Add New Project → Import* the GitHub repo, **Root Directory = `dashboard`**.

Make two random secrets (run twice):

```powershell
-join ((48..57)+(97..122) | Get-Random -Count 40 | % {[char]$_})
```

Use one as `TELEMETRY_TOKEN` (Streamlit app / replayer ↔ Vercel) and one as `PREDICT_API_KEY` (optional API key).

Local session variables (copy `.env.example` to `.env`, fill it, then load it):

```powershell
Get-Content .env | ? { $_ -and $_ -notmatch '^#' } | % { $k,$v = $_ -split '=',2; Set-Item "env:$k" $v }
```

## 1. Environment (workshop ch. 02-03)

```powershell
uv sync                      # Python 3.12 venv from uv.lock
uv run ruff check .
uv run pytest -q             # synthetic fixtures, no real data needed
```

## 2. Data versioning with DVC on DagsHub (ch. 04)

```powershell
uv run dvc init
uv run dvc remote add -d origin "https://dagshub.com/$env:DAGSHUB_OWNER/$env:DAGSHUB_REPO.dvc"
uv run dvc remote modify origin --local auth basic
uv run dvc remote modify origin --local user $env:DAGSHUB_OWNER
uv run dvc remote modify origin --local password $env:DAGSHUB_TOKEN
uv run dvc add data/raw/houses_for_sale_properties_2022_2023.csv data/raw/ikman_western_houses_2025.csv data/raw/ikman_western_houses.csv
uv run dvc add data/processed/cleaned_22_23_house_catboost_ready.csv data/processed/cleaned_25_house_catboost_ready.csv
uv run dvc add data/production/labelled.csv
uv run dvc push
```

Git stores only the small `.dvc` pointer files; the CSV bytes live on DagsHub.

## 3. Experiments, tuning, reproducible pipeline (ch. 05)

Set `DAGSHUB_OWNER/REPO/TOKEN` first so MLflow logs to `https://dagshub.com/<owner>/<repo>.mlflow`
(without them it logs to a local `mlflow.db`).

```powershell
uv run python -m src.data          # prepare: clean, features, LVI-deflated target, splits
uv run python -m src.experiments   # baselines vs ensembles -> reports/experiments.md
uv run python -m src.tune          # Optuna (CatBoost) -> reports/best_params.json
uv run dvc repro                   # prepare -> train -> evaluate (SHAP) ; writes dvc.lock
uv run dvc push
```

Check DagsHub → *Experiments* for runs, and `reports/figures/` for SHAP plots.

## 4. Quality gate and registry (ch. 05 §11)

```powershell
$env:ALLOW_FIRST_MODEL = "1"       # only for the very first model (no champion yet)
uv run python -m src.gate
Remove-Item env:ALLOW_FIRST_MODEL
```

The registry model `western-house-price` gets alias `@champion` only **after** the production
deployment is verified (`src.registry promote`, run by CD).

## 5. Serve locally and in Docker (ch. 06)

```powershell
uv run uvicorn app.main:app --port 7860      # http://localhost:7860 (UI), /docs (API)
docker build -t western-house-price .
docker run --rm -p 7860:7860 -e HF_MODEL_REPO=$env:HF_MODEL_REPO western-house-price
uv run --with streamlit streamlit run ui/streamlit_app.py   # public UI, locally (port 8501)
```

## 6. Dashboard on Vercel + Neon (ch. 07-08)

Vercel project → Settings → Environment Variables (server-side, **no** `NEXT_PUBLIC_`):
`DATABASE_URL`, `TELEMETRY_TOKEN`, `HF_MODEL_REPO`, `APP_URL` (Streamlit URL), `GITHUB_REPO_URL`,
`DAGSHUB_REPO_URL`.
Redeploy. Check: `POST /api/events` without token → 401; the page shows "N/A" until data arrives.
Make sure Vercel *Deployment Protection* does not block the production URL.

## 7. Deploy: model on Hugging Face, app on Streamlit Community Cloud (ch. 09)

Free hosts for Docker apps now need a card (Render) or a paid plan (Hugging Face Docker/Gradio
Spaces), so the public deployment uses two free services:

* **Hugging Face model repo** = the production artifact. `scripts/deploy.py` uploads
  `model.cbm` + metadata + `release.json` (git SHA, metrics) to `main` and tags it with the SHA.
* **Streamlit Community Cloud** = the public app (`ui/streamlit_app.py`). It loads the release
  on `main`, re-checks every 5 minutes, explains each estimate with SHAP and sends prediction /
  feedback / validation-error events to the Vercel dashboard. Code changes redeploy
  automatically on every push to `main`.

The FastAPI service (`app/main.py`, `/predict`, `/feedback`, `/docs`) is still part of the
project and runs locally or in Docker (§5); it is not publicly hosted.

First release from your machine (committed **and pushed** code only - the version is the git SHA):

```powershell
uv run python scripts/deploy.py      # publish model -> download the tag back -> smoke test
uv run python scripts/check_live.py  # HF main serves this commit
uv run python -m src.registry promote
uv run python scripts/publish_snapshot.py release
```

One-time Streamlit setup (share.streamlit.io, sign in with GitHub, no card):

1. *Create app → Deploy a public app from GitHub*: repo, branch `main`,
   main file path `ui/streamlit_app.py`, choose a custom subdomain.
2. *Advanced settings*: Python **3.12**; Secrets (TOML):
   ```toml
   HF_MODEL_REPO = "<hf-user>/western-house-price-model"
   TELEMETRY_URL = "https://<vercel-app>/api/events"
   TELEMETRY_TOKEN = "<same as Vercel>"
   ```
3. Deploy. Dependencies come from `ui/requirements.txt`. Make one estimate: it appears in the
   dashboard's *Recent predictions*.

Streamlit apps sleep after a period without visits; opening the URL shows a "wake up" button
and the app is back in about a minute. Open it before a demo.

Publish the dataset (assignment §2.2):

```powershell
uv run python scripts/publish_dataset.py --repo <hf-user>/western-province-house-prices
```

## 8. GitHub Actions CI / CD / CT (ch. 10)

Repo → Settings → Secrets and variables → Actions:

| Variables | Secrets |
|---|---|
| `DAGSHUB_OWNER`, `DAGSHUB_REPO` | `DAGSHUB_TOKEN` |
| `HF_MODEL_REPO` | `HF_TOKEN` |
| `ALLOW_FIRST_MODEL` = `1` (first run only, then `0`) | `DATABASE_URL` |

Settings → Environments → `production` (add yourself as required reviewer if available).
Settings → Actions → General → *Allow GitHub Actions to create pull requests*.

| Workflow | Trigger | Does |
|---|---|---|
| `ci.yml` | PR, manual | lint, tests, `dvc pull/status`, gate, PR comment, dashboard build |
| `cd.yml` | push to `main`, manual | gate → publish model to HF + smoke test of the published artifact → live check → promote + snapshot |
| `monitor.yml` | every 12 h, manual | production-SHA check (HF `release.json`), export predictions, drift + live MAPE, snapshot, trigger retrain |
| `retrain.yml` | monitor / manual | export feedback → `dvc add` → `dvc repro` → gate → `dvc push` → PR |

Vercel redeploys the dashboard on every push by itself.

## 9. Production simulation and retraining drill (ch. 11)

```powershell
# The replayer loads the published model from HF and sends events like the app does
uv run python replayer/replay.py --mode normal --rows 50 --no-feedback   # healthy traffic
uv run python replayer/replay.py --mode bug --rows 30 --no-feedback      # 422 contract errors
uv run python replayer/replay.py --mode future --rows 300               # 2025 market + feedback
uv run python replayer/replay.py --mode recent --rows 300               # Oct-Dec 2026 + feedback
gh workflow run monitor.yml            # or Actions → Monitor → Run workflow
gh workflow run retrain.yml -f reason="drill"
```

Expected: the dashboard shows the 422 rate from the bug run; the future run raises live MAPE
and the drift share (sub-location mix and sizes changed); retrain opens a PR with the gate
report; merging it runs CD, which deploys and promotes the new champion.

## 10. Rollback

Re-release a known-good commit: `git switch --detach <sha>`, `uv run dvc pull`,
`uv run python scripts/deploy.py` (puts that model back on HF `main`; the app picks it up within
5 minutes), then `src.registry promote` and `publish_snapshot.py release`; return with
`git switch main`.

## Acceptance checklist

- [ ] `pytest` and `ruff` green; `uv.lock` committed
- [ ] Data on DagsHub (DVC), dataset + card public on HF Datasets
- [ ] Experiments + tuning runs visible on DagsHub MLflow; SHAP plots in `reports/figures`
- [ ] HF `release.json` shows the deployed git SHA; Streamlit app works; invalid input rejected
- [ ] Dashboard shows health, offline metrics, SHAP, requests, drift snapshot
- [ ] Monitor and Retrain workflows ran at least once
