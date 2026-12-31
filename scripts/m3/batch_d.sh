#!/usr/bin/env bash
# Milestone 3/4, batch D: vLLM-Metal serving every champion from the registry; served-score check, mixed-adapter
# bench, router end-to-end through the API, orchestrator eval on the simulator. Stops everything it started.
set -uo pipefail
cd "$(dirname "$0")/../.."
F=.venv/bin/forge
# Models another project left loaded in Ollama expire after their keep-alive; wait for that so vLLM gets memory.
wait_ollama_idle() { for i in $(seq 1 36); do curl -s localhost:11434/api/ps | grep -q '"name"' || return 0; sleep 10; done; }
run() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "!!! failed: $*"; }
EP=http://127.0.0.1:8101/v1
EXTRA='{"chat_template_kwargs": {"enable_thinking": false}}'

PLAN=$($F serve-plan 2>/dev/null) || { echo "serve-plan failed"; exit 1; }
echo "$PLAN"
CMD=$(echo "$PLAN" | .venv/bin/python -c "import json,sys; print(json.load(sys.stdin)['command'])")
CMD="${CMD/vllm serve/.venv-vllm/bin/vllm serve} --max-num-seqs 64"
echo "=== starting: $CMD"
wait_ollama_idle
eval "$CMD" > outputs/logs/vllm.log 2>&1 &
VLLM=$!
trap 'kill $VLLM $API 2>/dev/null; wait $VLLM 2>/dev/null; pkill -f "vllm serve Qwen/Qwen3-1.7B" 2>/dev/null; pkill -f "forge serve --port 8102" 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -sf $EP/models >/dev/null && break; sleep 5; done
curl -s $EP/models | .venv/bin/python -c "import json,sys; print([m['id'] for m in json.load(sys.stdin)['data']])"

for t in ledger promql rca k8s-fix; do
  run $F eval $t --endpoint $EP --model $t --extra-body "$EXTRA" --concurrency 8 --version v1 --limit 50 --label served-$t --no-track
done
run $F eval jenkins-pipeline --endpoint $EP --model jenkins-pipeline --extra-body "$EXTRA" --concurrency 8 --version v1 --limit 30 --label served-jenkins --no-track
run .venv/bin/python scripts/m3/bench_serving.py $EP 8
run .venv/bin/python scripts/m3/bench_serving.py $EP 32

ROUTER_DIR=outputs/router SERVE_ADAPTERS='["ledger","promql","jenkins-pipeline","rca","k8s-fix"]' \
  INFERENCE_BASE_URL=$EP INFERENCE_MODEL_PREFIX= INFERENCE_EXTRA_BODY="$EXTRA" $F serve --port 8102 > outputs/logs/api.log 2>&1 &
API=$!
sleep 8
run .venv/bin/python scripts/m3/router_e2e.py
run $F sre-eval --backend sim --per-fault 3 --endpoint $EP --model-prefix '' --out outputs/evals/sre-eval-sim.json
echo "=== $(date -u +%H:%M:%S) batch D done"
