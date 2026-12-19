FROM python:3.12-slim-bookworm
LABEL org.opencontainers.image.title="Churn API - Kubernetes MLOps lab"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt     && groupadd --gid 10001 mlops     && useradd --uid 10001 --gid mlops --no-create-home mlops
COPY --chown=10001:10001 src ./src
COPY --chown=10001:10001 data/raw.csv ./data/raw.csv
RUN mkdir -p models registry logs reports data/splits     && chown -R 10001:10001 /app
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
