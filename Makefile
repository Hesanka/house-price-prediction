# Linux / CI / Git Bash helpers. On Windows PowerShell run the `uv run ...` commands directly.
.PHONY: install lint format test data experiments tune repro gate promote serve docker-build docker-run dvc-auth deploy ui monitor

install: ; uv sync
lint: ; uv run ruff check .
format: ; uv run ruff format . && uv run ruff check . --fix
test: ; uv run pytest -q
data: ; uv run python -m src.data
experiments: ; uv run python -m src.experiments
tune: ; uv run python -m src.tune
repro: ; uv run dvc repro
gate: ; uv run python -m src.gate --report reports/gate_report.md
promote: ; uv run python -m src.registry promote
serve: ; uv run uvicorn app.main:app --reload --port 7860
docker-build: ; docker build -t western-house-price .
docker-run: ; docker run --rm -p 7860:7860 western-house-price

dvc-auth:
	@uv run dvc remote modify origin --local auth basic
	@uv run dvc remote modify origin --local user "$$DAGSHUB_OWNER"
	@uv run dvc remote modify origin --local password "$$DAGSHUB_TOKEN"

deploy: ; uv run python scripts/deploy.py
ui: ; uv run --with streamlit streamlit run ui/streamlit_app.py
monitor:
	uv run python -m monitoring.export --hours 168 --out monitoring/current.csv
	uv run python -m monitoring.drift_check --current monitoring/current.csv
