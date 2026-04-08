# ── base image ───────────────────────────────────────────────────────────────
# CPU-only image for local testing. For EC2 GPU swap to:
#   pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# ── system deps ──────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y \
    swig \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ── working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── python deps ──────────────────────────────────────────────────────────────
# copy requirements first so Docker caches this layer
# only rebuilds when requirements.txt changes, not when code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── copy source code ──────────────────────────────────────────────────────────
COPY . .

# ── default command ───────────────────────────────────────────────────────────
# can override at runtime: docker run ... python evaluate.py --checkpoint ...
CMD ["python", "train.py", "--config", "configs/ppo_config.yaml"]
