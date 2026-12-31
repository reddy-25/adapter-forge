#!/usr/bin/env bash
# Milestone 1, batch B: best ledger recipe as LoRA and QLoRA at equal steps (test scored once), promotion gate,
# then promql and jenkins-pipeline adapters. Run under scripts/with_lock.sh.
set -uo pipefail
cd "$(dirname "$0")/../.."
F=.venv/bin/forge
BASE=Qwen/Qwen3-1.7B
run() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "!!! failed: $*"; }

run .venv/bin/python scripts/m1/make_configs.py
# ledger prompt v2 (credit-card purchases are debits, from the error analysis): re-score base and reference
run $F eval ledger --model $BASE --version v1 --limit 100 --label base-promptv2
run $F eval ledger --model $BASE --adapter outputs/ledger-spike-lora-qwen3/adapter --version v1 --limit 100 --label spike-lora-promptv2
run $F eval ledger --reference --model local-gemma3-4b --version v1 --limit 100 --concurrency 2 --label ref-gemma3-4b-promptv2
curl -s localhost:11434/api/generate -d '{"model":"gemma3:4b","keep_alive":0}' >/dev/null
run $F train --config configs/ledger/ledger-m1-lora.yaml
run $F train --config configs/ledger/ledger-m1-qlora.yaml
run $F eval ledger --model $BASE --adapter outputs/ledger-m1-lora/adapter --version v1 --limit 100 --label m1-lora
run $F eval ledger --model $BASE --adapter outputs/ledger-m1-qlora/adapter --version v1 --limit 100 --label m1-qlora-bf16base
run $F eval ledger --model $BASE --adapter outputs/ledger-m1-qlora/adapter --quant 4bit --version v1 --limit 100 --label m1-qlora-4bitbase
run $F promote ledger --task ledger --version v1 --split val --limit 100

run $F eval promql --reference --model local-gemma3-4b --version v1 --limit 100 --concurrency 2 --label ref-gemma3-4b
curl -s localhost:11434/api/generate -d '{"model":"gemma3:4b","keep_alive":0}' >/dev/null
run $F train --config configs/promql/promql-m1-lora.yaml
run $F eval promql --model $BASE --adapter outputs/promql-m1-lora/adapter --version v1 --limit 100 --label m1-lora
run $F promote promql --task promql --version v1 --split val --limit 100

run $F train --config configs/jenkins-pipeline/jenkins-pipeline-m1-lora.yaml
run $F eval jenkins-pipeline --model $BASE --adapter outputs/jenkins-pipeline-m1-lora/adapter --version v1 --limit 50 --label m1-lora
run $F promote jenkins-pipeline --task jenkins-pipeline --version v1 --split val --limit 40
echo "=== $(date -u +%H:%M:%S) batch B done"
