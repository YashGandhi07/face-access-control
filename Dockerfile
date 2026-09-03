FROM python:3.11-slim

WORKDIR /srv

# Belt-and-suspenders for the torch/faiss/onnxruntime OpenMP conflict (see
# app/__init__.py) -- primarily a macOS dev-machine issue, harmless here.
ENV KMP_DUPLICATE_LIB_OK=TRUE
ENV OMP_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Schema changes go through Alembic now (migrations/) -- applying head on
# every container start is idempotent (a no-op once already at head) and
# keeps a fresh container from booting against a stale schema.
CMD alembic upgrade head && uvicorn app.api.main:app --host 0.0.0.0 --port 8000
