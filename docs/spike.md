# Milestone 0 spike: results

Run on 2026-12-30. Every number below came from a command in this repo on the machine described here. The runs are
small on purpose: they measure speed and memory and check that the pipeline works end to end. They are not tuned
results.

## Setup

| | |
|---|---|
| Machine | MacBook Pro, Apple M3 Pro, 18 GB unified memory, macOS 26.6.2 |
| Training stack | Python 3.12.11, torch 2.16.0 (MPS), transformers 5.27.1, peft 0.22.0, trl 1.21.0, accelerate 1.16.0, bitsandbytes 0.51.0 |
| Tracking | MLflow client 3.19.0, server 3.8.1 (docker compose, Postgres 16, local artifact store) |
| Serving | vLLM 0.36.0 (CPU wheel for macOS arm64) + vllm-metal 0.36.0.dev20261230 (MLX 0.32.5), in a separate venv `.venv-vllm` |
| Data | `forge data ledger --version v1` (seed 7): 2000 train / 200 val / 300 test, 33 templates split by template: 22 train, 5 val, 6 test. The test templates never appear in training |
| Eval | first 100 test examples, greedy decoding, max 128 new tokens, batch 8 for local HF runs. Qwen3 runs with thinking off (`enable_thinking=False`) |

Other projects' Docker stacks were running at the same time, so the speed numbers are a little pessimistic.

## 1. Base model choice: Qwen3-1.7B

The same LoRA run (`configs/ledger/spike-lora-qwen25.yaml` and `spike-lora-qwen3.yaml`) was trained on each
candidate: 400 training examples, 1 epoch, 50 steps, effective batch 8, r=16, alpha=32, all linear layers,
lr 2e-4 cosine, max length 384.

| | Qwen2.5-1.5B-Instruct | Qwen3-1.7B |
|---|---|---|
| Base: valid JSON / exact match / mean field acc | 1.00 / 0.01 / 0.608 | 1.00 / 0.01 / 0.723 |
| Base: generation speed (HF, MPS, batch 8) | 147 tok/s | 118 tok/s |
| LoRA training throughput (tokens incl. prompt) | 260 tok/s | 214 tok/s |
| LoRA training wall time (50 steps) | 387 s | 476 s |
| LoRA training peak memory (MPS driver) | 7.38 GB | 7.96 GB |
| **Adapter: valid JSON / exact match / mean field acc** | 1.00 / 0.61 / 0.927 | **1.00 / 0.78 / 0.962** |

Per field, base → adapter:

| Field | Qwen2.5 base → adapter | Qwen3 base → adapter |
|---|---|---|
| amount | 1.00 → 1.00 | 1.00 → 1.00 |
| direction | 0.42 → 0.96 | 0.44 → 0.82 |
| merchant | 0.64 → 0.98 | 0.88 → 1.00 |
| category | 0.33 → 0.70 | 0.43 → 0.95 |
| balance | 0.30 → 0.93 | 0.75 → 1.00 |
| date | 0.96 → 0.99 | 0.84 → 1.00 |

**Decision: Qwen3-1.7B.** It scores higher both before and after fine-tuning (+17 points exact match with the same
adapter recipe), and it has a native tool-calling format, which `k8s-fix` and the MCP tools need. It is about 18%
slower to train and 0.6 GB heavier, which is acceptable on this machine. Both are Apache-2.0. Qwen3's thinking mode
must be turned off for these structured-output tasks (chat template flag, also on vLLM through
`chat_template_kwargs`).

Notes:
- The base models already produce valid JSON 100% of the time with this prompt. They get the schema wrong: they mix up
  debit and credit, take a credit limit for a balance, pick weak categories. That is what the adapter fixes.
- After training, Qwen3's `direction` (0.82) is its weakest field. The error analysis belongs in milestone 1.
- Token throughput counts all non-padding input tokens (the system prompt is about 170 of the ~250 tokens per
  example). Loss is computed on the assistant completion only (TRL prompt/completion format, `completion_only_loss`).

## 2. bitsandbytes 4-bit (QLoRA) on MPS: works

- `scripts/spike/bnb_mps_check.py`: an NF4 `Linear4bit` layer quantizes, runs forward and backpropagates into a
  trainable branch on `mps`. Its output matches the CPU path (mean abs error vs. fp32 is 0.0415 on both).
- The full model loads in 4-bit on MPS (`q_proj` is `Linear4bit` with `Params4bit` uint8 weights). Memory
  footprint: 1.12 GB, against about 3.1 GB in bf16.
- QLoRA training on MPS (`scripts/spike/qlora_mps_try.py configs/ledger/spike-qlora.yaml 10`, Qwen2.5-1.5B, 10
  steps, otherwise the same settings as the LoRA run): 234 tok/s, **peak 4.93 GB**, against 260 tok/s and 7.38 GB for
  bf16 LoRA. The QLoRA run was 10 steps and the LoRA run 50, so treat the speed comparison as rough. The memory
  difference is large and clear.
- Result for the harness: `TorchCapabilities.bitsandbytes_4bit` probes a tiny NF4 layer on the device instead of
  assuming that only CUDA works. If the probe fails (older bitsandbytes, a different platform),
  `on_unsupported_quant: error` stops the run with `UnsupportedQuantizationError`, and `fallback` trains
  full-precision LoRA with a logged warning. Both paths are unit-tested. The design still calls for the definitive
  LoRA vs. QLoRA table to come from a CUDA run. Now the Mac can produce a preliminary one.

## 3. Serving: vLLM-Metal multi-LoRA works with PEFT adapters as they are

One server with the Qwen3-1.7B base and two adapters, `ledger` (r=16, all linear, 400 examples) and `ledger-small`
(r=8, attention only, 160 examples, `configs/ledger/spike-lora-small.yaml`). The adapter is chosen per request
through the OpenAI-compatible API (`model` = adapter name):

```
.venv-vllm/bin/vllm serve Qwen/Qwen3-1.7B --served-model-name base --port 8101 --max-model-len 2048 \
  --gpu-memory-utilization 0.45 --enable-lora --max-lora-rank 16 --max-loras 2 \
  --lora-modules ledger=outputs/ledger-spike-lora-qwen3/adapter \
                 ledger-small=outputs/ledger-spike-lora-small-qwen3/adapter
```

- vllm-metal's `feature_support.py` serves LoRA on its default MLX runner (not on the PyTorch-MPS runner, and not with
  GGUF checkpoints). The PEFT `adapter_model.safetensors` + `adapter_config.json` written by the trainer load
  directly. No conversion was needed, so the llama.cpp fallback was not needed either.
- First attempt failed with `--gpu-memory-utilization 0.35`: not enough room for the KV cache at
  `max_model_len` 2048 (0.12 GiB available, 0.22 GiB needed). 0.45 works.
- `scripts/spike/serve_check.py` (100 test examples, sequential requests,
  [results](spike-results/vllm_metal_multilora.json)):

| Target | Valid JSON | Exact match | Mean field acc | Same model under HF + PEFT |
|---|---|---|---|---|
| base | 1.00 | 0.01 | 0.718 | 0.01 / 0.723 |
| ledger | 1.00 | 0.77 | 0.960 | 0.78 / 0.962 |
| ledger-small | 1.00 | 0.73 | 0.940 | (not run) |

  The served scores match the local PEFT scores within one example, so the server applies the right adapter.
  Outputs differ between base and each adapter on 98% of prompts, and between the two adapters on 22%.
- Single-stream speed: about 32 output tok/s per request, including HTTP and prefill. `scripts/spike/concurrent_mixed.py`:
  48 concurrent requests spread across base / ledger / ledger-small finished in 8.3 s, **334 output tok/s
  aggregate**, so continuous batching across different adapters works on Metal.
- The `forge serve` API (port 8102) was run against this server. An explicit adapter goes to that adapter. A request
  with no adapter goes through the router's `none` fallback to the base model. An unknown adapter returns 404.

## 4. MLflow

- Training runs log params, the dataset manifest (version, template split, sha256 per split), loss curves, speed and
  memory metrics, and the adapter directory as an artifact. The adapter is registered with alias `candidate`.
  Registry state after the spike: `ledger` v1 (Qwen2.5 run), `ledger` v2 (Qwen3 run, the current candidate),
  `ledger-small` v1 (Qwen2.5) and v2 (Qwen3, candidate).
- The adapter source is the plain PEFT artifact directory (`mlflow-artifacts:/…/artifacts/adapter`), not an MLflow
  model flavor, because vLLM consumes the PEFT files directly.
- Eval runs log the scores and a per-example predictions table (`eval/test_predictions.json`).
- The MLflow server (3.8.1) and client (3.19.0) differ in version. Logging, artifacts and registry aliases all
  worked. The stack uses about 360 MB (MLflow 304 MB, Postgres 55 MB).

## 5. What changed in the plan

- Base model fixed to **Qwen3-1.7B**, thinking off.
- QLoRA can be developed and compared on the Mac. The final table still comes from CUDA.
- Local serving uses **vLLM-Metal**, the same engine and API as CUDA vLLM, so the llama.cpp fallback is dropped.
  Serving code needs only the `model = adapter` path for vLLM. The llama-server path stays in the backend client but
  is untested.
- vLLM is installed in its own venv (it pins a nightly torch that conflicts with the training venv).
