#!/usr/bin/env bash
set -euo pipefail
: "${PROJECT_ID:?Set PROJECT_ID}"
: "${REGION:?Set REGION}"
AR_REPO="${AR_REPO:-synmini-validation}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REGISTRY="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet

echo "[1/3] Build DB image"
docker build -t "${REGISTRY}/demo-db:latest" "${ROOT}/db-service"
docker push "${REGISTRY}/demo-db:latest"

echo "[2/3] Build Agent image"
docker build -t "${REGISTRY}/mock-agent:latest" "${ROOT}/agent-service"
docker push "${REGISTRY}/mock-agent:latest"

echo "[3/3] Fetch existing Router source into temporary build context"
git clone --depth 1 https://github.com/notate-lab/synmini_router.git "${WORK}/synmini_router"
for f in server.py router_engine.py requirements.txt model_bundle.json; do
  test -f "${WORK}/synmini_router/${f}" || { echo "Missing required Router file: ${f}" >&2; exit 1; }
  cp "${WORK}/synmini_router/${f}" "${WORK}/"
done
cp "${ROOT}/config/routing_config.yaml" "${WORK}/routing_config.yaml"
cat > "${WORK}/Dockerfile" <<'DOCKER'
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py router_engine.py model_bundle.json routing_config.yaml ./
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
DOCKER
docker build -t "${REGISTRY}/synmini-router:latest" "${WORK}"
docker push "${REGISTRY}/synmini-router:latest"

echo "Images pushed to ${REGISTRY}"
