# AdSkipper detector image. Builds for amd64 and arm64 (Oracle A1) from the same file.
# Put this file in the root of your server repo, next to server.py.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Jerusalem \
    HOME=/home/app

# ffmpeg: decodes the station streams. tini: a real PID 1 (forwards SIGTERM, reaps zombie ffmpeg children).
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg tini tzdata \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) PyTorch from the CPU-only index (has x86_64 and aarch64 wheels; skips GBs of CUDA libs).
#    requirements-torch.txt holds ONLY torch, pinned to what you run today.
# 2) Everything else from PyPI (requirements-docker.txt = requirements.txt minus torch; requirements.txt itself is
#    left alone because start.sh hashes it to decide when to rebuild the laptop's .venv).
COPY requirements-torch.txt requirements-docker.txt ./
RUN pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-docker.txt

# Non-root user; /data is a mounted volume owned by the same uid (see bootstrap-server.sh).
RUN useradd --create-home --uid 10001 app
COPY --chown=app:app . .
# panns_inference reads $HOME/panns_data/class_labels_indices.csv at import time and otherwise shells out to wget,
# which python:slim does not have. The CSV ships in the repo (.home/panns_data/); put it where the library looks.
RUN mkdir -p /home/app/panns_data && cp .home/panns_data/class_labels_indices.csv /home/app/panns_data/ \
 && chown -R app:app /home/app/panns_data
USER app

EXPOSE 8765

# Liveness only. Readiness (/readyz) is for deploys and uptime probes, not for Docker.
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8765/healthz', timeout=4).status == 200 else 1)"

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "server.py"]
