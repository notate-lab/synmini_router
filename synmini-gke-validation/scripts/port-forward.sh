#!/usr/bin/env bash
set -euo pipefail
kubectl port-forward -n synmini svc/synmini-router 8000:8000 &
P1=$!
kubectl port-forward -n synmini svc/sales-db 8101:8000 &
P2=$!
kubectl port-forward -n synmini svc/customer-db 8102:8000 &
P3=$!
kubectl port-forward -n synmini svc/documents-db 8103:8000 &
P4=$!
kubectl port-forward -n synmini svc/sales-agent 8201:8000 &
P5=$!
kubectl port-forward -n synmini svc/customer-agent 8202:8000 &
P6=$!
kubectl port-forward -n synmini svc/documents-agent 8203:8000 &
P7=$!
trap 'kill $P1 $P2 $P3 $P4 $P5 $P6 $P7 2>/dev/null || true' EXIT
wait
