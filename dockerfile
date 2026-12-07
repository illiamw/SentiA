
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/

COPY ./classifier /app/classifier
COPY ./transcritor /app/transcritor
COPY ./summary /app/summary
COPY ./classifier/models/sentiment_model_v0 /app/classifier/models/sentiment_model_v0

ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
