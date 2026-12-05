# Local serving image (FastAPI + Gradio). The public app is the Streamlit UI (ui/); this image is
# for local / self-hosted use. The model is not baked in: at start-up app.fetch_model pulls the
# current release from the Hugging Face model repo (HF_MODEL_REPO).
#
# Local: docker build -t western-house-price .
#        docker run --rm -p 7860:7860 -e HF_MODEL_REPO=<hf-user>/western-house-price-model western-house-price
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 appuser
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 GRADIO_ANALYTICS_ENABLED=False \
    HF_HUB_DISABLE_TELEMETRY=1 PORT=7860

COPY deploy/requirements-serve.txt requirements-serve.txt
RUN pip install --upgrade pip && pip install -r requirements-serve.txt

COPY --chown=1000:1000 app/ app/
RUN mkdir models && chown 1000:1000 models

USER appuser
EXPOSE 7860
HEALTHCHECK --start-period=60s CMD python -c "import os,urllib.request;urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"
# PORT defaults to 7860; hosts that inject PORT are respected.
CMD ["sh", "-c", "python -m app.fetch_model && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
