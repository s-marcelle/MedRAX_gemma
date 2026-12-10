# MedRAX web deployment.
#
# GPU variant (for the local torch tools): build with
#   docker build --build-arg BASE=nvidia/cuda:12.1.1-runtime-ubuntu22.04 -t medrax .
# CPU-only lightweight variant (OpenAI/VQA tools only — set MEDRAX_DEVICE=cpu):
#   docker build -t medrax .
ARG BASE=python:3.11-slim
FROM ${BASE}

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MEDRAX_UPLOAD_DIR=/data/temp

WORKDIR /app
COPY pyproject.toml README.md ./
COPY medrax ./medrax
RUN pip install . && pip install fastapi "uvicorn[standard]" python-multipart

COPY main.py interface.py app.py ./
COPY medrax/docs ./medrax/docs
COPY web ./web
COPY assets ./assets

# Temp uploads / logs live on a volume so containers stay stateless & restartable
VOLUME ["/data"]

EXPOSE 8000
# Single worker: model weights load once per process. Scale by running more
# containers behind a load balancer with sticky sessions (or Postgres checkpointer).
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
