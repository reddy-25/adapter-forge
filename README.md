# Adapter Forge

[![ci](https://github.com/reddy-25/adapter-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/reddy-25/adapter-forge/actions/workflows/ci.yml)

One small open model, several LoRA adapters fine-tuned for real engineering tasks (Kubernetes fixes, RCA, Jenkins
pipelines, PromQL, bank SMS parsing), a router that picks the adapter, and multi-LoRA serving with vLLM and llm-d.
Each adapter is scored by an automatic check against the base model and a prompted frontier model.

Status: milestone 0 (spike) done. Base model Qwen3-1.7B. A tiny `ledger` LoRA (400 examples, 8 minutes on an M3 Pro)
lifts exact match on unseen SMS formats from 0.01 to 0.78, and vLLM-Metal serves the base + 2 adapters per request.
See [docs/spike.md](docs/spike.md) for the measured numbers and [docs/DESIGN.md](docs/DESIGN.md) for the design and
milestones. Numbers appear here only once measured.

## Layout

```
forge/
  core/      settings (pydantic-settings), structured logging, OpenTelemetry, composition root
  data/      dataset generators per adapter (ledger: synthetic bank / UPI SMS, template-disjoint splits)
  train/     YAML run config, device + quantization selection, TRL SFT, MLflow tracking and registry
  evals/     automatic checkers per adapter, eval runner (local HF model or any OpenAI-compatible server)
  router/    request → adapter routing (interface + `none` fallback now, embedding classifier later)
  serve/     FastAPI in front of the multi-LoRA backend: controllers / services / repositories / models
configs/     one YAML per training run
scripts/     spike scripts (bitsandbytes on MPS, serving checks)
docker-compose.yml   MLflow server + Postgres (project name adapter-forge)
```

## Quick start

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[train,serve,dev]"
cp .env.example .env
docker compose up -d                      # MLflow on http://127.0.0.1:8105

.venv/bin/forge data ledger --version v1  # synthetic SMS → data/ledger/v1/{train,val,test}.jsonl
.venv/bin/forge eval ledger --model Qwen/Qwen3-1.7B --version v1 --limit 100
.venv/bin/forge train --config configs/ledger/spike-lora-qwen3.yaml
.venv/bin/forge eval ledger --model Qwen/Qwen3-1.7B --adapter outputs/ledger-spike-lora-qwen3/adapter \
  --version v1 --limit 100
```

Training picks the device at runtime (`cuda` → `mps` → `cpu`), logs to MLflow (and to Weights & Biases when
`WANDB_API_KEY` is set), and registers the adapter with the `candidate` alias. `quant: 4bit` selects QLoRA.

Serving on a Mac uses vLLM with the vllm-metal plugin in its own venv; the exact command is in
[docs/spike.md](docs/spike.md#3-serving-vllm-metal-multi-lora-works-with-peft-adapters-as-they-are). `forge serve`
(port 8102) puts the API in front of it.

## Checks

```bash
.venv/bin/ruff check forge tests && .venv/bin/mypy && .venv/bin/pytest
```

All data is synthetic: generated names, accounts and amounts, no real SMS or personal data.
