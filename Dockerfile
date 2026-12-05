# Local image (same as the Space image). Build: docker build -t house-price . ; run: docker run -p 7860:7860 house-price
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 appuser
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 GRADIO_ANALYTICS_ENABLED=False

COPY deploy/requirements-serve.txt requirements-serve.txt
RUN pip install --upgrade pip && pip install -r requirements-serve.txt

COPY --chown=1000:1000 app/ app/
COPY --chown=1000:1000 models/ models/
COPY --chown=1000:1000 version.txt version.txt

USER appuser
EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:7860/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
