# ==============================================================================
# Stage 1: Build React + TypeScript + Tailwind Dashboard
# ==============================================================================
FROM node:22-alpine AS frontend-builder

WORKDIR /app/dashboard
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci

COPY dashboard/ ./
RUN npm run build

# ==============================================================================
# Stage 2: Production Python Real-Time Regime Engine + API + Forward-Test Worker
# ==============================================================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HOST=0.0.0.0 \
    PORT=8765 \
    ENABLE_FORWARD_TEST_RECORDER=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Minimal OS dependencies (libgomp1 if LightGBM is ever used, curl for healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend source, DB schema, locked production models, and static OOS bundle
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY db/ ./db/
COPY paxg_regime_features.py ./
COPY outputs/artifacts/*.joblib ./outputs/artifacts/
COPY outputs/artifacts/*_manifest.json ./outputs/artifacts/
COPY outputs/dashboard/dashboard_data.json ./outputs/dashboard/dashboard_data.json

# Copy built React production bundle from Stage 1
COPY --from=frontend-builder /app/dashboard/dist ./dashboard/dist

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8765/api/health || exit 1

CMD ["python", "scripts/serve_realtime.py", "--host", "0.0.0.0", "--port", "8765", "--with-recorder"]
