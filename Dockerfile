FROM python:3.12-slim

WORKDIR /app

# ffmpeg decodes the uploaded video; libgl1 and libglib2.0-0 are needed at
# runtime by the OpenCV wheel that mediapipe pulls in.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-vision.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-vision.txt

# Face models (~40 MB, checksum-verified) are baked into the image.
COPY scripts/download_models.py ./scripts/
RUN python scripts/download_models.py --dest /app/models/verification
ENV VERIFICATION_MODELS_DIR=/app/models/verification \
    WHISPER_MODEL_PATH=/app/models/whisper

COPY app/ ./app/

RUN useradd -m -u 1000 appuser && mkdir -p /app/models/whisper \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD curl -fs http://localhost:8000/api/v1/health || exit 1

# Listen on all interfaces inside the container; publish the port explicitly.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
