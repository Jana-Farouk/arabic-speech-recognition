
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV OMP_NUM_THREADS=2
ENV MKL_NUM_THREADS=2
ENV HF_HOME=/app/.cache/huggingface

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies using CPU-only PyTorch
COPY requirements.txt .

ARG TORCH_VERSION

RUN pip install --no-cache-dir \
    "torch==${TORCH_VERSION}" \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY main.py whisper_inference.py artst_inference.py ./
COPY static/ ./static/
COPY models/ ./models/

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "main:app", \
     "--host", "0.0.0.0", "--port", "8000"]
