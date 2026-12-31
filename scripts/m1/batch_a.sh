#!/usr/bin/env bash
# Milestone 1, batch A: baselines for ledger / promql / jenkins-pipeline, spike-adapter predictions for the
# ledger error analysis, then the ledger Optuna sweep. Run under scripts/with_lock.sh.
set -uo pipefail
cd "$(dirname "$0")/../.."
F=.venv/bin/forge
BASE=Qwen/Qwen3-1.7B
run() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "!!! failed: $*"; }

run $F eval ledger --reference --model local-gemma3-4b --version v1 --limit 100 --concurrency 2 --label ref-gemma3-4b
run $F eval promql --reference --model local-gemma3-4b --version v1 --limit 100 --concurrency 2 --label ref-gemma3-4b
run $F eval jenkins-pipeline --reference --model local-gemma3-4b --version v1 --limit 50 --concurrency 2 --label ref-gemma3-4b
curl -s localhost:11434/api/generate -d '{"model":"gemma3:4b","keep_alive":0}' >/dev/null

run $F eval ledger --model $BASE --version v1 --limit 100 --label base
run $F eval ledger --model $BASE --adapter outputs/ledger-spike-lora-qwen3/adapter --version v1 --limit 100 --label spike-lora
run $F eval promql --model $BASE --version v1 --limit 100 --label base
run $F eval jenkins-pipeline --model $BASE --version v1 --limit 50 --label base

run $F sweep --config configs/sweeps/ledger-v1.yaml
echo "=== $(date -u +%H:%M:%S) batch A done"
