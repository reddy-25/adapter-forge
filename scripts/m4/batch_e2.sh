#!/usr/bin/env bash
# Batch E2: re-runs the simulator-vs-kind check after the termination-grace / ConfigMap-restart fix, and the
# orchestrator on kind with constrained decoding. Deletes the cluster at the end.
set -uo pipefail
cd "$(dirname "$0")/../.."
F=.venv/bin/forge
EP=http://127.0.0.1:8101/v1
wait_ollama_idle() { for i in $(seq 1 36); do curl -s localhost:11434/api/ps | grep -q '"name"' || return 0; sleep 10; done; }
run() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "!!! failed: $*"; }
VLLM=
trap '.venv/bin/python -c "from forge.sandbox import live; live.delete()"; [ -n "$VLLM" ] && kill $VLLM 2>/dev/null' EXIT

run .venv/bin/python -c "from forge.sandbox import live; live.create(('busybox:1.36','busybox:1.36.1','busybox:1.37'))"
run .venv/bin/python scripts/m2/live_check.py outputs/evals/k8s-fix-test-m1-lora.jsonl 14

CMD=$($F serve-plan 2>/dev/null | .venv/bin/python -c "import json,sys; print(json.load(sys.stdin)['command'])")
CMD="${CMD/vllm serve/.venv-vllm/bin/vllm serve}"
wait_ollama_idle
eval "$CMD" > outputs/logs/vllm-e2.log 2>&1 &
VLLM=$!
for i in $(seq 1 120); do curl -sf $EP/models >/dev/null && break; sleep 5; done
run $F sre-eval --backend kind --per-fault 2 --structured --endpoint $EP --out outputs/evals/sre-eval-kind-structured.json
echo "=== $(date -u +%H:%M:%S) batch E2 done"
