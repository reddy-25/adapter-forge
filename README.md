# Adapter Forge

[![ci](https://github.com/reddy-25/adapter-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/reddy-25/adapter-forge/actions/workflows/ci.yml)

One small open model, several LoRA adapters fine-tuned for real engineering tasks (Kubernetes fixes, RCA, Jenkins
pipelines, PromQL, bank SMS parsing), a router that picks the adapter, and multi-LoRA serving with vLLM and llm-d.
Each adapter is scored by an automatic check against the base model and prompted general models, up to a 120B one.

Status: milestones 0–3 measured, milestone 4 (SRE loop) and the llm-d manifests built; milestone 5 (CUDA) not
started (no NVIDIA GPU). Base model Qwen3-1.7B, everything trained and served on an M3 Pro (18 GB). Full write-up:
[docs/writeup.md](docs/writeup.md). Dated log with every number and decision: [docs/PROGRESS.md](docs/PROGRESS.md).

## Results

Test splits hold out whole templates / phrasings / (fault, service) scenarios. All columns use the same prompts and
the same checkers; only the model differs. gemma3:4b runs locally on Ollama. gpt-oss-120b (OpenAI's open-weight model)
runs on free hosted tiers through the LLM gateway (Groq `openai/gpt-oss-120b`, falling back to Cloudflare Workers AI
`@cf/openai/gpt-oss-120b` when Groq's daily cap is hit; each prediction records which one answered), with
`reasoning_effort: low`, temperature 0 and 1024 extra tokens for its hidden reasoning. The free limits allow only
the first 20 test examples per task for it.

| adapter | automatic check | base 1.7B | gemma3:4b | gpt-oss-120b (n=20) | LoRA 1.7B |
|---|---|---|---|---|---|
| `ledger` (bank SMS → JSON), n=100 | exact match | 0.23 | 0.30 | 0.75 | **0.91** |
| `promql`, n=100 | same result on a seeded Prometheus | 0.08 | 0.17 | **0.85** | 0.44 |
| `jenkins-pipeline`, n=50 | lint + every requested construct | 0.00 | 0.02 | 0.75 | **0.84** |
| `rca`, n=100 | right service + fault + verbatim evidence | 0.07 | 0.25 | 0.60 | **0.73** |
| `k8s-fix`, n=100 | cluster healthy after the commands | 0.00 | 0.23 | 0.80 | **0.86** |

**1.7B adapter vs. 120B general model, on the same 20 test examples per task** (`evals/results/gateway-reference.json`):

| adapter | base 1.7B | gemma3:4b | gpt-oss-120b | LoRA 1.7B | gpt-oss-120b served by (Groq / Cloudflare) |
|---|---|---|---|---|---|
| `ledger` | 0.25 | 0.05 | 0.75 | **1.00** | 20 / 0 |
| `promql` | 0.05 | 0.15 | **0.85** | 0.55 | 8 / 12 |
| `jenkins-pipeline` | 0.00 | 0.00 | 0.75 | 0.80 | 0 / 20 |
| `rca` | 0.05 | 0.30 | 0.60 | 0.70 | 0 / 20 |
| `k8s-fix` | 0.00 | 0.20 | 0.80 | 0.85 | 0 / 20 |

With n=20 one example is 0.05, so jenkins-pipeline, rca and k8s-fix are ties within noise. The adapter clearly wins
only on `ledger` and clearly loses on `promql`: on templates held out from training, the adapter's 9 misses use the
wrong grouping or function (a quantile where an average was asked), while gpt-oss's 3 misses only drop a `sum()`.
Where gpt-oss loses points, it is mostly on house conventions the adapters were trained on: the rca fault taxonomy
(`memory_leak` called `oom_limit`), the merchant field for ATM / UPI SMS in ledger, the `credentials` construct in
Jenkinsfiles. So a 1.7B adapter matches or beats a 120B general model on four of five narrow tasks, partly because it
learned the checker's conventions, and loses on the most open-ended one. llama-3.3-70b (Cloudflare) was not run:
the gpt-oss fallback used up Cloudflare's daily free allowance first.

Ledger is the M0 spike adapter with prompt v2; the current registry champion (sweep recipe) scores 0.78, the gate
picked it on a validation slice that shares templates with training (explained in the write-up). Each adapter: one
epoch, 120–400 examples, 6–13 minutes on MPS. Router (embedding + logistic regression): 98.7%
accuracy over 5 adapters + `none`, 0.9% wrong-adapter rate. QLoRA vs LoRA on MPS: 5.5 vs 8.2 GB peak, 0.71 vs 0.78
exact match. Training targets for promql / jenkins / rca / k8s-fix come from the generators' ground truth, which
favours the adapters on house conventions; see the write-up.

## Layout

```
forge/
  core/          settings (pydantic-settings), structured logging, OpenTelemetry, composition root
  tasks/         one Task per adapter (load, prompt, score); everything else takes a task by injection
  data/          generators per adapter, versioned JSONL store with manifests
  train/         TRL SFT, device + quantization, Optuna sweeps, MLflow tracking / registry, eval-gated promotion
  evals/         checkers per adapter, eval runner (local HF or any OpenAI-compatible server), error analysis
  sandbox/       shop app manifests, fault injectors, health simulator, policy layer, kubectl subset, kind backend
  tools/         MCP servers (Kubernetes, Prometheus, Jenkins), embedding tool selection
  router/        embedding + logistic regression router with `none` fallback
  orchestrator/  SRE diagnose → fix → verify loop with budgets, rollback, tracing
  serve/         FastAPI in front of vLLM (controllers / services / repositories / models), demo page
configs/         YAML per training run and sweep
scripts/         batch scripts per milestone, lock wrapper, live checks, serving bench
deploy/llm-d/    InferencePool + EPP + HTTPRoute, CUDA vLLM overlay, kind simulator overlay
evals/results/   collected eval summaries, sweep, router and tool-selection reports
docker-compose.yml   MLflow + Postgres; seeded Prometheus (profile promql)
```

## Quick start

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[train,serve,router,tools,dev]"
cp .env.example .env
docker compose up -d                      # MLflow on http://127.0.0.1:8105

.venv/bin/forge data ledger --version v1  # synthetic SMS → data/ledger/v1/{train,val,test}.jsonl
.venv/bin/forge eval ledger --model Qwen/Qwen3-1.7B --version v1 --limit 100
.venv/bin/forge train --config configs/ledger/spike-lora-qwen3.yaml
.venv/bin/forge eval ledger --model Qwen/Qwen3-1.7B --adapter outputs/ledger-spike-lora-qwen3/adapter \
  --version v1 --limit 100
.venv/bin/forge promote ledger --task ledger --version v1   # candidate → champion if it beats the champion on val
.venv/bin/forge sweep --config configs/sweeps/ledger-v1.yaml
.venv/bin/forge serve-plan                                  # vLLM command for every registry champion
```

The other adapters follow the same pattern (`forge data promql`, `forge eval promql ...`); `scripts/m*/batch_*.sh`
are the exact command sequences behind the numbers above.

Training picks the device at runtime (`cuda` → `mps` → `cpu`), logs to MLflow (and to Weights & Biases when
`WANDB_API_KEY` is set), and registers the adapter with the `candidate` alias. `quant: 4bit` selects QLoRA.

Training is local (PyTorch + PEFT + TRL, Optuna, MLflow) and calls no model API. Everything that calls a model, the
eval references, the serving API and the SRE orchestrator, uses an OpenAI-compatible client set by URL + key + model
name; the default is a shared LiteLLM gateway on `localhost:8090`, and pointing the URL at vLLM talks to it directly:

```bash
export LLM_API_KEY=...                                      # the gateway key; never commit it
.venv/bin/forge eval promql --reference --model gpt-oss-120b --version v1 --limit 20   # any gateway model name
scripts/gateway/batch_ref.sh gpt-oss-120b 20                # all five tasks, then scripts/gateway/subset_table.py
# serving API / orchestrator: INFERENCE_BASE_URL (gateway, models forge-base / forge-<adapter>) or vLLM direct with
# INFERENCE_BASE_URL=http://127.0.0.1:8101/v1 INFERENCE_MODEL_PREFIX=
```

Serving on a Mac uses vLLM with the vllm-metal plugin in its own venv; the exact command is in
[docs/spike.md](docs/spike.md#3-serving-vllm-metal-multi-lora-works-with-peft-adapters-as-they-are). `forge serve`
(port 8102) puts the API in front of it.

## Checks

```bash
.venv/bin/ruff check forge tests && .venv/bin/mypy && .venv/bin/pytest
```

All data is synthetic: generated names, accounts and amounts, no real SMS or personal data.
