#!/usr/bin/env bash
# Reference column through the LLM gateway: a general model on the first N test examples of every adapter task, same
# prompts and checkers as base / adapter. Free tiers are small (Groq ~100 requests/day per model, 8k tokens/min), so
# N is small and concurrency 1. Usage: scripts/gateway/batch_ref.sh <gateway model> <n> [task ...]
# The gateway key comes from the Keychain into the environment of this process only.
set -uo pipefail
cd "$(dirname "$0")/../.."
F=.venv/bin/forge
MODEL=${1:?gateway model}; N=${2:?n}; shift 2
TASKS=${*:-ledger promql jenkins-pipeline rca k8s-fix}
LLM_API_KEY=$(security find-generic-password -a reddy-25 -s llm-gateway-master-key -w)
export LLM_API_KEY
run() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "!!! failed: $*"; }
for t in $TASKS; do
  run $F eval "$t" --reference --model "$MODEL" --version v1 --limit "$N" --label "ref-$MODEL"
done
