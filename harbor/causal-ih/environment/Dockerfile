# CausalIH agent environment (also reused, as a fresh container, by the separate verifier).
# Pinned to the environment used to freeze the evaluation cases: torch 2.6.0+cu124, transformers 4.57.6.
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "transformers==4.57.6" "safetensors==0.8.0" "accelerate==1.16.0" \
    "huggingface_hub==0.36.2" "numpy==2.2.2" "pandas==3.1.2" "pytest==9.2.0"
RUN useradd -m -u 1000 -s /bin/bash agent
# Model weights in Hugging Face cache layout at the revisions in task/models.lock.json, prepared by
# harbor/prepare_models.py (Llama 3.1 is gated: the builder supplies them; they are never redistributed).
COPY models /models
# The public bundle: TASK.md, the causalih library, development data and cases, baselines, starter.
COPY task /task
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=/models CAUSALIH_HF_CACHES=/models \
    CAUSALIH_MODELS_LOCK=/task/models.lock.json PYTHONPATH=/task
# /task and /models are root-owned and read-only for the agent (uid 1000); it writes under /workspace.
RUN mkdir -p /workspace/submission && chown -R agent:agent /workspace
WORKDIR /workspace
