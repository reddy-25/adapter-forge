#!/usr/bin/env bash
# Batch E3: orchestrator on kind again after clearing stale Kubernetes events between scenarios (E2 showed events
# from earlier scenarios being read as evidence). Records and pushes the results, deletes the cluster.
set -uo pipefail
cd "$(dirname "$0")/../.."
F=.venv/bin/forge
EP=http://127.0.0.1:8101/v1
wait_ollama_idle() { for i in $(seq 1 36); do curl -s localhost:11434/api/ps | grep -q '"name"' || return 0; sleep 10; done; }
run() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "!!! failed: $*"; }
trap '.venv/bin/python -c "from forge.sandbox import live; live.delete()"; pkill -f "vllm serve Qwen/Qwen3-1.7B" 2>/dev/null' EXIT

run .venv/bin/python -c "from forge.sandbox import live; live.create(('busybox:1.36','busybox:1.36.1','busybox:1.37'))"
CMD=$($F serve-plan 2>/dev/null | .venv/bin/python -c "import json,sys; print(json.load(sys.stdin)['command'])")
CMD="${CMD/vllm serve/.venv-vllm/bin/vllm serve}"
wait_ollama_idle
eval "$CMD" > outputs/logs/vllm-e3.log 2>&1 &
for i in $(seq 1 120); do curl -sf $EP/models >/dev/null && break; sleep 5; done
run $F sre-eval --backend kind --per-fault 2 --endpoint $EP --model-prefix '' --out outputs/evals/sre-eval-kind-e3.json
run $F sre-eval --backend kind --per-fault 2 --structured --endpoint $EP --model-prefix '' --out outputs/evals/sre-eval-kind-e3-structured.json
pkill -f "vllm serve Qwen/Qwen3-1.7B"
echo "=== $(date -u +%H:%M:%S) batch E3 done"

run .venv/bin/python scripts/m4/record_e2.py --sre-only
git add docs/PROGRESS.md evals/results && git commit -q -m "Milestone 4 kind results after clearing stale events (batch E3)" && {
  T=$(security find-generic-password -a reddy-25 -s github-reddy-25 -w)
  git -c http.extraHeader="AUTHORIZATION: basic $(printf 'x-access-token:%s' "$T" | base64)" push -q origin main
}
