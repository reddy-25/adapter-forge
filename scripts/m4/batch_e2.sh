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
trap '.venv/bin/python -c "from forge.sandbox import live; live.delete()"; [ -n "$VLLM" ] && kill $VLLM 2>/dev/null; pkill -f "vllm serve Qwen/Qwen3-1.7B" 2>/dev/null; pkill -f "forge serve --port 8102" 2>/dev/null' EXIT

run .venv/bin/python -c "from forge.sandbox import live; live.create(('busybox:1.36','busybox:1.36.1','busybox:1.37'))"
run .venv/bin/python scripts/m2/live_check.py outputs/evals/k8s-fix-test-m1-lora.jsonl 14

CMD=$($F serve-plan 2>/dev/null | .venv/bin/python -c "import json,sys; print(json.load(sys.stdin)['command'])")
CMD="${CMD/vllm serve/.venv-vllm/bin/vllm serve}"
wait_ollama_idle
eval "$CMD" > outputs/logs/vllm-e2.log 2>&1 &
VLLM=$!
for i in $(seq 1 120); do curl -sf $EP/models >/dev/null && break; sleep 5; done
run $F sre-eval --backend kind --per-fault 2 --endpoint $EP --model-prefix '' --out outputs/evals/sre-eval-kind.json
run $F sre-eval --backend kind --per-fault 2 --structured --endpoint $EP --model-prefix '' --out outputs/evals/sre-eval-kind-structured.json
kill $VLLM 2>/dev/null; pkill -f "vllm serve Qwen/Qwen3-1.7B"; VLLM=

# llm-d manifests on kind with the inference simulator (EPP now has a scheduler config)
K="kubectl --context kind-af-sandbox"
run $K apply -f https://github.com/kubernetes-sigs/gateway-api/releases/download/v1.3.0/standard-install.yaml
run $K apply -f https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/v1.0.0/manifests.yaml
run $K apply -k deploy/llm-d/overlays/kind-sim
run $K -n adapter-forge wait --for=condition=Available deployment --all --timeout=300s
run $K -n adapter-forge get pods,inferencepool -o wide
$K -n adapter-forge logs deploy/adapter-forge-epp --tail=20 > outputs/logs/epp.log 2>&1
$K -n adapter-forge port-forward deploy/adapter-forge-vllm 8191:8101 > /dev/null 2>&1 &
PF=$!; sleep 4
run curl -s localhost:8191/v1/models
run curl -s localhost:8191/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"rca","messages":[{"role":"user","content":"hi"}],"max_tokens":8}'
kill $PF
echo "=== $(date -u +%H:%M:%S) batch E2 done"

# Record and push the results (runs unattended; repo-local commit identity, token only in a per-command header)
run .venv/bin/python scripts/m4/record_e2.py
git add docs/PROGRESS.md evals/results && git commit -q -m "Milestone 4 kind results (batch E2)" && {
  T=$(security find-generic-password -a reddy-25 -s github-reddy-25 -w)
  git -c http.extraHeader="AUTHORIZATION: basic $(printf 'x-access-token:%s' "$T" | base64)" push -q origin main
}
