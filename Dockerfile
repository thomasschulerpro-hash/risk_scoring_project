# Image de déploiement de la démo Streamlit (scoring crédit).
# Build :  docker build -t credit-scoring .
# Run   :  docker run -p 8501:8501 credit-scoring  ->  http://localhost:8501
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8501

# libgomp1 : requis à l'exécution par LightGBM (OpenMP)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dépendances d'abord (cache de couche Docker)
COPY requirements-deploy.txt .
RUN pip install -r requirements-deploy.txt

# Code et modèles nécessaires au scoring en ligne (modèle conforme + calibré)
COPY pyproject.toml ./
COPY src/ ./src/
COPY app/ ./app/
COPY models/lightgbm.joblib models/lightgbm_calibrated.joblib \
     models/feature_template.json models/business_threshold.json \
     models/calibration_metrics.json ./models/

EXPOSE 8501

# $PORT permet aux plateformes (Render, etc.) d'imposer le port ; 8501 par défaut.
CMD ["sh", "-c", "streamlit run app/streamlit_app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
