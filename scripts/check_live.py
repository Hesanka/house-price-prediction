"""Fail unless production is healthy and serving the checked-out git commit."""

import os
import subprocess

import httpx

expected = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
url = os.environ["HF_SPACE_URL"].rstrip("/")
body = httpx.get(url + "/health", timeout=60).raise_for_status().json()
print(body)
if body.get("status") != "healthy" or body.get("model_version") != expected:
    raise SystemExit(f"Production is not healthy at {expected}; stop.")
