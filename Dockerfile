FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    NUMBA_CACHE_DIR=/app/.numba_cache \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    h5py==3.14.0 \
    joblib==1.6.0 \
    keras==3.15.1 \
    librosa==0.11.0 \
    matplotlib==3.11.2 \
    numpy==2.4.6 \
    pandas==3.0.6 \
    praat-parselmouth==0.4.7 \
    scikit-learn==1.9.1 \
    soundfile==0.14.0 \
    tensorflow-cpu==2.21.0 \
    fastapi \
    uvicorn \
    python-multipart

COPY Caracteristicas.py /app/Caracteristicas.py
# Caracteristicas.py importa config.py
COPY config.py /app/config.py
COPY models /app/models
COPY models_prueba /app/models_prueba
COPY output_base /app/output_base
COPY output_base_espanol /app/output_base_espanol
COPY oraciones.txt /app/oraciones.txt
COPY interfaz_bmw /app/interfaz_bmw

RUN mkdir -p /app/.numba_cache && python -c "import numpy as np, librosa; y = np.sin(np.linspace(0, 100, 16000)).astype(np.float32); librosa.feature.mfcc(y=y, sr=16000, n_mfcc=16); librosa.pyin(y, fmin=60, fmax=500, sr=16000); librosa.lpc(y[:400].astype(np.float64), order=16)"

ENV HOST=0.0.0.0
ENV PORT=8080
ENV PRODUCTION=true
EXPOSE 8080

CMD ["python", "interfaz_bmw/server.py"]
