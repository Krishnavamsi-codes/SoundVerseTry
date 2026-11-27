# UNTESTED: written without a Docker install on the dev machine; run `docker compose build app` once to verify.
# No Playwright base-image tag is pinned: `playwright install --with-deps chromium` fetches the browser and system
# libraries matching the installed playwright package.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg rubberband-cli libsndfile1 make git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CPU-only torch keeps the image small
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
# requirements.txt pins torch-free packages; basic-pitch needs --no-deps (its numpy pin has no 3.12 wheel)
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir --no-deps basic-pitch==0.4.0 \
 && python -m playwright install --with-deps chromium
COPY . .
RUN pip install --no-cache-dir --no-deps -e .
# TODO: pre-download Beat This!, Demucs and Basic Pitch weights here so the first request is not slow.

ENV DATA_DIR=/data
EXPOSE 8000
CMD ["uvicorn", "beatagent.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
