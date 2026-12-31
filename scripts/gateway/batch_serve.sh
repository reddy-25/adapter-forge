#!/usr/bin/env bash
# vLLM-Metal serving every registry champion on :8101, reached through the LLM gateway as forge-base / forge-<adapter>
# (entries in the gateway's config.yaml). Scores the same examples direct and through the gateway, then checks the
# serving API and the orchestrator on their gateway defaults. Run under scripts/with_lock.sh; stops what it started.
set -uo pipefail
cd "$(dirname "$0")/../.."
F=.venv/bin/forge
run() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "!!! failed: $*"; }
EP=http://127.0.0.1:8101/v1
GW=http://localhost:8090/v1
EXTRA='{"chat_template_kwargs": {"enable_thinking": false}}'
LLM_API_KEY=$(security find-generic-password -a reddy-25 -s llm-gateway-master-key -w)
export LLM_API_KEY
trap 'kill $VLLM $API 2>/dev/null; pkill -f "vllm serve Qwen/Qwen3-1.7B" 2>/dev/null; pkill -f "forge serve --port 8102" 2>/dev/null' EXIT

CMD=$($F serve-plan 2>/dev/null | .venv/bin/python -c "import json,sys; print(json.load(sys.stdin)['command'])")
CMD="${CMD/vllm serve/.venv-vllm/bin/vllm serve} --max-num-seqs 64"
echo "=== starting: $CMD"
eval "$CMD" > outputs/logs/vllm-gw.log 2>&1 &
VLLM=$!
for i in $(seq 1 90); do curl -sf $EP/models > /dev/null && break; kill -0 $VLLM 2>/dev/null || break; sleep 5; done
curl -sf $EP/models > /dev/null || { echo "vllm did not come up"; exit 1; }

for t in promql ledger; do
  run $F eval $t --endpoint $EP --model $t --extra-body "$EXTRA" --concurrency 8 --version v1 --limit 50 \
    --label direct-$t --no-track
  run $F eval $t --endpoint $GW --model forge-$t --extra-body "$EXTRA" --concurrency 8 --version v1 --limit 50 \
    --label gateway-$t --no-track
done

# serving API and orchestrator on their defaults (INFERENCE_BASE_URL = gateway, prefix forge-)
ROUTER_DIR=outputs/router SERVE_ADAPTERS='["ledger","promql","jenkins-pipeline","rca","k8s-fix"]' \
  $F serve --port 8102 > outputs/logs/api-gw.log 2>&1 &
API=$!
sleep 8
run .venv/bin/python scripts/m3/router_e2e.py
run $F sre-eval --backend sim --per-fault 3 --out outputs/evals/sre-eval-sim-gateway.json
