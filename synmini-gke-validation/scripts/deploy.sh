#!/usr/bin/env bash
set -euo pipefail
: "${PROJECT_ID:?Set PROJECT_ID}"
: "${REGION:?Set REGION}"
AR_REPO="${AR_REPO:-synmini-validation}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REGISTRY="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}"

kubectl apply -f "${ROOT}/k8s/namespace.yaml"
kubectl apply -f "${ROOT}/k8s/configmap.yaml"

sed "s|DB_IMAGE|${REGISTRY}/demo-db:latest|g" "${ROOT}/k8s/db.yaml" | kubectl apply -f -
sed "s|AGENT_IMAGE|${REGISTRY}/mock-agent:latest|g" "${ROOT}/k8s/agents.yaml" | kubectl apply -f -
sed "s|ROUTER_IMAGE|${REGISTRY}/synmini-router:latest|g" "${ROOT}/k8s/router.yaml" | kubectl apply -f -

kubectl rollout status deployment/synmini-router -n synmini --timeout=10m
kubectl rollout status deployment/sales-db -n synmini --timeout=5m
kubectl rollout status deployment/customer-db -n synmini --timeout=5m
kubectl rollout status deployment/documents-db -n synmini --timeout=5m
kubectl rollout status deployment/sales-agent -n synmini --timeout=5m
kubectl rollout status deployment/customer-agent -n synmini --timeout=5m
kubectl rollout status deployment/documents-agent -n synmini --timeout=5m
kubectl get pods,svc,pvc -n synmini
