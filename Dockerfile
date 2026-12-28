FROM python:3.11-slim

# xgboost needs this library, slim images don't have it
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY scripts/predict.py scripts/predict.py
COPY model/model.bin model/model.bin

EXPOSE 9696

ENTRYPOINT ["uvicorn", "predict:app", "--app-dir", "scripts", "--host", "0.0.0.0", "--port", "9696"]