#!/usr/bin/env bash
# Milestone 2/3/4, batch E: kind sandbox. Simulator-vs-live check, adapter replay on kind, orchestrator on kind
# (vLLM-Metal for the adapters), llm-d manifests on kind with the simulator. Deletes the cluster at the end.
set -uo pipefail
cd "$(dirname "$0")/../.."
F=.venv/bin/forge
# Models another project left loaded in Ollama expire after their keep-alive; wait for that so vLLM gets memory.
wait_ollama_idle() { for i in $(seq 1 36); do curl -s localhost:11434/api/ps | grep -q '"name"' || return 0; sleep 10; done; }
run() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "!!! failed: $*"; }
EP=http://127.0.0.1:8101/v1
trap '.venv/bin/python -c "from forge.sandbox import live; live.delete()"; kill $VLLM 2>/dev/null; pkill -f "vllm serve Qwen/Qwen3-1.7B" 2>/dev/null; pkill -f "forge serve --port 8102" 2>/dev/null' EXIT

run .venv/bin/python -c "from forge.sandbox import live; live.create(('busybox:1.36','busybox:1.36.1','busybox:1.37'))"
PRED=$(ls outputs/evals/k8s-fix-test-m1-lora.jsonl 2>/dev/null)
run .venv/bin/python scripts/m2/live_check.py $PRED 14

CMD=$($F serve-plan 2>/dev/null | .venv/bin/python -c "import json,sys; print(json.load(sys.stdin)['command'])")
CMD="${CMD/vllm serve/.venv-vllm/bin/vllm serve}"
wait_ollama_idle
eval "$CMD" > outputs/logs/vllm-e.log 2>&1 &
VLLM=$!
for i in $(seq 1 120); do curl -sf $EP/models >/dev/null && break; sleep 5; done
run $F sre-eval --backend sim --per-fault 3 --endpoint $EP --model-prefix '' --out outputs/evals/sre-eval-sim.json
run $F sre-eval --backend kind --per-fault 2 --endpoint $EP --model-prefix '' --out outputs/evals/sre-eval-kind.json
kill $VLLM; wait $VLLM 2>/dev/null

# llm-d manifests on kind with the inference simulator
K="kubectl --context kind-af-sandbox"
run $K apply -f https://github.com/kubernetes-sigs/gateway-api/releases/download/v1.3.0/standard-install.yaml
run $K apply -f https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/v1.0.0/manifests.yaml
run $K apply -k deploy/llm-d/overlays/kind-sim
run $K -n adapter-forge wait --for=condition=Available deployment --all --timeout=300s
run $K -n adapter-forge get pods,inferencepool -o wide
$K -n adapter-forge port-forward deploy/adapter-forge-vllm 8191:8101 > /dev/null 2>&1 &
PF=$!; sleep 4
run curl -s localhost:8191/v1/models
run curl -s localhost:8191/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"rca","messages":[{"role":"user","content":"hi"}],"max_tokens":8}'
kill $PF
echo "=== $(date -u +%H:%M:%S) batch E done"
