FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg rubberband-cli libsndfile1 make git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CPU-only torch keeps the image small
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
# basic-pitch needs --no-deps (its numpy pin has no 3.12 wheel)
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir --no-deps basic-pitch==0.4.0 \
 && python -m playwright install --with-deps chromium
COPY . .
RUN pip install --no-cache-dir --no-deps -e . && chmod +x docker/entrypoint.sh

# Bake model weights into the image so the first request is not slow and evals need no network.
RUN python -c "from beat_this.inference import Audio2Beats; Audio2Beats(checkpoint_path='final0', device='cpu', dbn=False)" \
 && python -c "from demucs.pretrained import get_model; get_model('htdemucs')"

ENV DATA_DIR=/data
EXPOSE 8000
ENTRYPOINT ["docker/entrypoint.sh"]
CMD ["uvicorn", "beatagent.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
