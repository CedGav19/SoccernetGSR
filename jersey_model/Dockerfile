# ── Dockerfile pour DGX Spark (Grace Blackwell GB10) ─────────────────────────
# Base : PyTorch NGC avec CUDA 12.8 — compatible Blackwell / ARM64
FROM nvcr.io/nvidia/pytorch:25.03-py3

WORKDIR /app

# Dépendances Python
COPY requirement.txt .
RUN pip install --no-cache-dir -r requirement.txt

# Code source
COPY detectjersey_number.py .

# Variables d'environnement par défaut
ENV IMG_DIR=/data/img1

# Point d'entrée
CMD ["python", "detectjersey_number.py"]
