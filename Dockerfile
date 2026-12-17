FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1 is the OpenMP runtime LightGBM needs on Debian-based images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt

COPY src ./src

RUN useradd --create-home appuser && mkdir /mlflow && chown appuser:appuser /mlflow
USER appuser

EXPOSE 8000
CMD ["uvicorn", "src.heartwise.api:app", "--host", "0.0.0.0", "--port", "8000"]
