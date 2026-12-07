# Build the React/Vite frontend.
FROM node:22-bookworm-slim AS frontend-build
WORKDIR /frontend
COPY aria-frontend/package.json aria-frontend/package-lock.json ./
RUN npm ci
COPY aria-frontend/ ./
RUN npm run build

# Run FastAPI and serve the compiled frontend from the same origin.
FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ARIA_ENV=production \
    UVICORN_WORKERS=1

WORKDIR /app

# PDF extraction/OCR runtime dependencies and FAISS/OpenMP runtime support.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libgomp1 poppler-utils tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY . ./
COPY --from=frontend-build /frontend/dist ./aria-frontend/dist

EXPOSE 10000
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
