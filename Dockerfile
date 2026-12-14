# UNTESTED: this image has not been built or run yet. Treat it as a starting point.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app

# libgomp is required by LightGBM wheels
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY configs ./configs
COPY data/processed ./data/processed
COPY artifacts ./artifacts

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "demand_planner.api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
