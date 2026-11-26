FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY prepare_dataset.py app.py ./
COPY notebooks ./notebooks

EXPOSE 8501 8888

# Default: aplikasi Streamlit. Untuk pipeline saja gunakan:
#   docker compose run --rm pipeline
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
