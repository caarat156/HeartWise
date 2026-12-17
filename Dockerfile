FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src

RUN useradd --system --uid 10001 --create-home app \
    && mkdir -p /mlflow \
    && chown app:app /mlflow

USER app

EXPOSE 8000 5000

CMD ["uvicorn", "src.heartwise.api:app", "--host", "0.0.0.0", "--port", "8000"]
