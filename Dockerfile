FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PROMPTSHIELD_POLICY=/app/policies/default.yaml \
    PROMPTSHIELD_AUDIT_LOG=/app/logs/audit.jsonl \
    PROMPTSHIELD_MODEL=/app/models/promptshield-clf.joblib

WORKDIR /app
RUN useradd --create-home --uid 10001 shield

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY policies ./policies
RUN pip install . && mkdir -p logs models \
    && promptshield train --out /app/models/promptshield-clf.joblib \
    && chown -R shield:shield /app

USER shield
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "promptshield.api:app", "--host", "0.0.0.0", "--port", "8000"]
