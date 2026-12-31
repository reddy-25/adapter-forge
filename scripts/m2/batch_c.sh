#!/usr/bin/env bash
# Milestone 2/3, batch C: rca and k8s-fix baselines, adapters and promotion; tool selection eval; router.
set -uo pipefail
cd "$(dirname "$0")/../.."
F=.venv/bin/forge
BASE=Qwen/Qwen3-1.7B
run() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "!!! failed: $*"; }

# jenkins-pipeline retried here at per-device batch 1 (batch 4 at seq 1024 swapped in batch B)
run $F train --config configs/jenkins-pipeline/jenkins-pipeline-m1-lora.yaml
run $F eval jenkins-pipeline --model $BASE --adapter outputs/jenkins-pipeline-m1-lora/adapter --version v1 --limit 50 --label m1-lora
run $F promote jenkins-pipeline --task jenkins-pipeline --version v1 --split val --limit 30

run $F eval rca --reference --model local-gemma3-4b --version v1 --limit 100 --concurrency 2 --label ref-gemma3-4b
run $F eval k8s-fix --reference --model local-gemma3-4b --version v1 --limit 100 --concurrency 2 --label ref-gemma3-4b
run $F router-train --version v1
run $F tools-eval --split test --limit 60
curl -s localhost:11434/api/generate -d '{"model":"gemma3:4b","keep_alive":0}' >/dev/null

run $F eval rca --model $BASE --version v1 --limit 100 --label base
run $F eval k8s-fix --model $BASE --version v1 --limit 100 --label base
run $F train --config configs/rca/rca-m1-lora.yaml
run $F eval rca --model $BASE --adapter outputs/rca-m1-lora/adapter --version v1 --limit 100 --label m1-lora
run $F promote rca --task rca --version v1 --split val --limit 60
run $F train --config configs/k8s-fix/k8s-fix-m1-lora.yaml
run $F eval k8s-fix --model $BASE --adapter outputs/k8s-fix-m1-lora/adapter --version v1 --limit 100 --label m1-lora
run $F promote k8s-fix --task k8s-fix --version v1 --split val --limit 60
run $F tools-eval --split test --limit 60 --first-call 40 --out outputs/evals/tools-eval-firstcall.json
echo "=== $(date -u +%H:%M:%S) batch C done"
