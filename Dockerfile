# One container for the whole website: the React dashboard + the read-only API.
# Two stages: the first builds the dashboard with Node, the second is a small
# Python image that only keeps the built files. Node never ships.

# ---- Stage 1: build the React dashboard ----
FROM node:24-alpine AS ui
WORKDIR /ui
COPY ui/package.json ui/package-lock.json ./
RUN npm ci
COPY ui/ ./
RUN npm run build

# ---- Stage 2: the app that actually runs ----
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Take the latest security fixes for the system libraries (openssl, zlib, ...).
# The trivy scan in CI fails the build if a fixable HIGH or CRITICAL one is left.
RUN apt-get update && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-web.txt ./
RUN pip install --no-cache-dir -r requirements-web.txt

COPY api/ api/
COPY --from=ui /ui/dist ui/dist
# Only the result files the API reads. No LLM logs, no news data, no keys.
COPY evals/results/leaderboard_2025.csv evals/results/leaderboard_2025.md \
     evals/results/season_2025_equity.csv evals/results/season_2025_decisions.csv \
     evals/results/skill_vs_luck.md evals/results/
COPY evals/results/rising/report.md evals/results/rising/
COPY evals/results/q1/report.md evals/results/q1/
COPY evals/results/week4/spread.md evals/results/week4/
COPY evals/results/injection/report.md evals/results/injection/

# Don't run as root inside the container.
RUN useradd --create-home --uid 10001 arena
USER arena

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
