# Adapter Forge: design

One small open base model, several LoRA adapters each fine-tuned for a real engineering task, a router that picks the
adapter for a request, and multi-LoRA serving with vLLM, then llm-d on Kubernetes. Every adapter has an automatic,
verifiable eval and is compared against the base model and a prompted frontier model.

Status (2026-12-31): milestones 0–3 measured; milestone 4 measured in the simulator, kind re-run pending; milestone
5 (CUDA) not started, no NVIDIA GPU. Results in the [README](../README.md) and [writeup.md](writeup.md); the dated
log with every number and decision is [PROGRESS.md](PROGRESS.md). Training runs locally (PyTorch + PEFT + TRL,
Optuna); everything that calls a model (eval references, the serving API, the orchestrator) goes through an
OpenAI-compatible client set by URL + key + model name, by default the shared LiteLLM gateway. The general-model
references are gemma3:4b (local) and gpt-oss-120b on free hosted tiers through that gateway (n=20 per task), on a
small fixed subset that fits the free limits. Numbers appear only after they are measured, with the hardware stated.

## 1. Goals and non-goals

Goals
- Show where fine-tuning beats prompting, per task, with honest numbers (base vs. fine-tuned vs. frontier).
- Compare LoRA and QLoRA, and the effect of hyperparameters, on the same tasks.
- Serve every adapter from one base model on one GPU (vLLM multi-LoRA) and route requests to the right one.
- Run end to end on a MacBook (Apple GPU through PyTorch MPS); the same code runs on NVIDIA CUDA unchanged.

Non-goals (for now)
- Pre-training or full fine-tuning. Models larger than ~4B. Multi-GPU training.
- Any company data or code. All training data is synthetic, public, or generated in our own sandbox.

## 2. Architecture

```
            ┌──────────── data + evals (per adapter) ────────────┐
 sandbox ──▶│ generators → train / val / test → checker (scorer) │
 (kind)     └───────────────┬─────────────────────────┬──────────┘
                            ▼                         ▼
                 train (PyTorch, PEFT, TRL)      eval runner
                 Optuna sweeps, LoRA / QLoRA     base vs. adapter vs. general models
                 (local, no model API)           (references via the LLM gateway)
                            │                         │
                            └────────▶ MLflow ◀───────┘
                                runs, datasets, metrics,
                                adapter registry (champion)
                                         │
 request ─▶ router (embedding + classifier) ─▶ llm-d gateway ─▶ vLLM: base + LoRA adapters
            "none" → base model                  (adapter-aware routing)
```

## 3. Adapters

| Adapter | Input → output | Automatic check |
|---|---|---|
| `ledger` | Bank / UPI SMS → expense JSON (amount, debit/credit, merchant, category, balance, date) | Field-level accuracy, exact-match JSON rate, valid-JSON rate |
| `jenkins-pipeline` | Request → declarative Jenkinsfile: Kubernetes pod agent, retry, timeout, try/catch, email in `post` | Jenkins declarative linter passes, then the pipeline **runs** on a local Jenkins with kind agents; required constructs present |
| `promql` | Question about metrics → PromQL | Query runs on a seeded Prometheus and returns the same result as the reference query |
| `rca` | Incident bundle (alert, logs, abnormal metrics, traces, K8s events, recent changes) → structured RCA report | Root-cause service top-1 / top-3 and fault type vs. the **injected** fault; every quoted evidence line must exist in the bundle; fix quality by a judge model (secondary only) |
| `k8s-fix` | Broken cluster + kubectl tools → diagnosis and fix (multi-turn) | Cluster healthy afterwards (pods ready, service reachable), no forbidden actions (deleting namespaces, etc.) |

A sixth class, `none`, means "no adapter fits": the router sends it to the base model.

### Data per adapter
- `ledger`: a synthetic SMS generator covering many bank and UPI formats; a small hand-labeled set from real SMS,
  anonymized, kept local and never committed.
- `jenkins-pipeline`: requests generated from a grid of features (agents, stages, retries, credentials, notifications);
  reference Jenkinsfiles written by a frontier model and kept only if they lint and run.
- `promql`: a seeded Prometheus with known series; questions and reference queries generated from templates and a
  frontier model, kept only if the reference runs and returns data.
- `rca`: the OpenTelemetry Demo in kind with fault injection (its feature flags plus our own: bad deploy, wrong
  config/secret, dependency down, memory leak, connection exhaustion, latency). Each run captures a bundle; the label is
  the injected fault. Training reports are written by a frontier model **given the answer as a hint**, kept only when
  correct and every quoted line checks out, then the small model trains on them **without** the hint. Public RCA
  benchmarks (e.g. RCAEval, to verify) as an extra test set if their license allows.
- `k8s-fix`: a fault injector for config-level faults (CrashLoopBackOff, wrong image tag, missing ConfigMap/Secret,
  bad Service selector, OOM limits, failing probes, PVC pending). Successful frontier-model trajectories become the SFT
  data (distillation). RL with verifiable rewards (GRPO) is a later milestone and needs CUDA.

Splits: train / validation / test per adapter, split by template or scenario (not by random row) so the test set holds
unseen formats. Sweeps optimize validation; the test set is scored once for the reported numbers.

## 4. Training

- PyTorch, Hugging Face `transformers`, `PEFT` (LoRA), `TRL` (SFT now, GRPO later).
- Device chosen at runtime: `cuda` → `mps` → `cpu`. 4-bit QLoRA (`bitsandbytes`) is enabled where a probe shows it
  works (CUDA, and MPS with bitsandbytes ≥ 0.51 per the spike). CUDA-only extras: flash-attention, vLLM rollouts for
  GRPO.
- Base model: **Qwen3-1.7B** (Apache-2.0), thinking mode off. Chosen in the spike over Qwen2.5-1.5B-Instruct: higher
  baseline and post-LoRA scores on `ledger` (exact match 0.78 vs. 0.61 with the same recipe) and a native
  tool-calling format, at ~18% lower training throughput. 3–4B only if evals need it.
- One YAML config per adapter run: base model, `quant: none | 4bit`, LoRA rank / alpha / dropout / target modules,
  learning rate and schedule, warmup, epochs, effective batch size, max sequence length, seed, dataset version.
- Chat template of the base model; loss on the assistant tokens only (TRL conversational prompt/completion rows).

### LoRA vs. QLoRA
Same data, seed, rank and steps; only the base precision changes. Compare peak memory, time, tokens/s and eval score.
QLoRA adapters are evaluated on both the full-precision base and a 4-bit base. The spike showed bitsandbytes 0.51 NF4
works on MPS (peak memory 4.9 GB vs. 7.4 GB for bf16 LoRA on Qwen2.5-1.5B), so a preliminary table comes from the Mac;
the definitive one still comes from a CUDA run. If the 4-bit probe fails, the run stops with a clear error or, if
configured, falls back to LoRA with a logged warning.

### Hyperparameter search
Optuna with an MLflow callback (each trial is a run). Search space: learning rate 5e-5–5e-4 (log), rank 8/16/32/64,
alpha 1× or 2× rank, dropout 0/0.05/0.1, target modules attention-only vs. all linear, 1–3 epochs with early stopping,
effective batch 8/16/32, cosine vs. linear schedule, 3–10% warmup.
Staged to fit a laptop: (1) broad search on `ledger` with short runs on a subset and pruning; (2) best 2–3 configs on the
other adapters, tuning only learning rate and rank; (3) full runs for the winners.

## 5. Tracking: MLflow

- Server in docker compose (Postgres backend, local or MinIO artifact store).
- Per training run: config, dataset version and hash, device, loss curves, system metrics, the adapter as an artifact.
- Per eval run: scores for base, adapter and general models on the same test set; per-example results table as an artifact.
- Registry: one registered model per adapter, aliases `candidate` and `champion`. Serving loads each adapter's
  `champion`; promotion and rollback move the alias.
- Router training runs: accuracy, per-class precision/recall, confusion matrix, chosen threshold.
- Weights & Biases is optional: when `WANDB_API_KEY` is set, the trainer reports to both (`report_to`), for its charts
  and shareable reports. MLflow stays the source of truth (registry, self-hosted, no account needed).

## 6. Router

- Embed the request (small embedding model), classify with logistic regression (or a small MLP) over the six classes.
- Below a confidence threshold, or class `none` → base model. Threshold chosen on validation to trade wrong-adapter
  rate against fallback rate.
- Callers may name the adapter directly and skip the router.
- Data: the adapters' training prompts plus off-topic prompts for `none`; test on held-out prompts.

## 7. Serving

- vLLM with `--enable-lora`: one copy of the base model, adapters chosen per request through the OpenAI-compatible
  API (`model` = adapter name). On the Mac via vLLM-Metal, which the spike showed serves multiple PEFT adapters as
  they are (mixed-adapter continuous batching: 334 output tok/s aggregate on an M3 Pro); vLLM on CUDA. llama.cpp is
  no longer needed.
- llm-d on Kubernetes: inference gateway with adapter-aware and cache-aware routing in front of vLLM pods. Developed
  in kind (with its GPU-free simulator if it fits); real throughput numbers only from an NVIDIA run.
- A thin API in front: router → gateway, with OpenTelemetry traces (router decision, adapter, latency, tokens).
- Model calls: one OpenAI-compatible client shape everywhere (eval runner, serving API, orchestrator), configured by
  settings: `LLM_BASE_URL` / `LLM_API_KEY` / `REFERENCE_MODEL` for references, `INFERENCE_BASE_URL` /
  `INFERENCE_API_KEY` / `INFERENCE_MODEL_PREFIX` for base + adapters. Default is the shared LiteLLM gateway on
  `localhost:8090`, where the vLLM server's models are registered as `forge-base` and `forge-<adapter>`; pointing
  the URL at vLLM (`:8101/v1`, empty prefix) talks to it directly. Each prediction records which deployment answered
  (`x-litellm-model-name`), so a provider fallback is visible in the results.
- Benchmarks (CUDA, later): multi-LoRA vs. separate merged models (memory, throughput, latency); llm-d routing vs.
  round-robin.

## 8. Tools: MCP servers and embedding-based tool selection

`k8s-fix`, `rca` and `promql` act through tools exposed as MCP servers, one per system:

| Server | Used by | Source |
|---|---|---|
| Kubernetes | `k8s-fix` (read + write), `rca` (read: pods, events, logs, rollout history) | an existing open-source Kubernetes MCP server if its tools and permission model are good enough (read-only mode, no namespace deletion); otherwise our own thin server over the Kubernetes API |
| Prometheus | `promql` (run and check queries), `rca` (abnormal metrics), orchestrator verify step | existing open-source Prometheus MCP server if it covers instant/range queries and series metadata; else our own |
| Jenkins | `jenkins-pipeline` checks, `rca` (recent builds and deploys as "recent changes") | existing open-source server if usable; else our own over the Jenkins REST API |

Forbidden actions (deleting namespaces, scaling system workloads, editing RBAC) are blocked in the server or a policy
layer in front of it, not left to the model.

**Tool selection.** The three servers together expose 50+ tools, and the model has ~1.5B parameters and a limited
context: sending every schema costs thousands of prompt tokens and makes wrong tool calls more likely. So each request
is embedded, matched against embeddings of each tool's name + description + argument names, and only the top-k tool
schemas go into the prompt (k tuned on validation; the agent can ask for "more tools" once if none fit).

Measured per adapter, on the held-out tasks:
- tool recall@k: share of the reference trajectory's tools that are in the selected set
- prompt tokens saved: all tools vs. selected tools
- task accuracy (the adapter's automatic check) with all tools vs. selected tools vs. the oracle tool set

## 9. SRE orchestrator (after the adapters work)

One request ("checkout latency is up", or an alert payload) runs a fixed pipeline of subagents. Each subagent is the
same base model with a different adapter, served by the same vLLM instance:

```
alert / request
   └─▶ diagnose (rca adapter, read-only k8s + prometheus + jenkins tools)
          └─▶ fix (k8s-fix adapter, write tools behind policy)       ← only if diagnosis confidence ≥ threshold
                 └─▶ verify recovery (promql adapter: the SLO query that fired, compared with its threshold)
                        └─▶ report: root cause, actions taken, evidence, recovered yes/no
```

- Budgets per request: max tool calls, max tokens and wall-clock per step and overall; the run stops cleanly when one
  is exhausted.
- Timeouts on every model and tool call; retries only for idempotent reads.
- Explicit failure handling: low-confidence diagnosis → report and stop without fixing; a fix that fails verification
  → roll back if the action is reversible, then escalate; every failure ends in a structured report, never silence.
- One OpenTelemetry trace per request: a span per step, per model call (adapter, tokens, latency) and per tool call
  (server, tool, arguments hash, result size), plus the routing and tool-selection decisions.
- Evaluated end to end in the kind sandbox with injected faults: diagnosis top-1, fix success (cluster healthy), time
  to recovery, budget overruns, and wrong-fix rate.

## 10. Repo layout

```
forge/            python package
  core/           settings, structured logging, OpenTelemetry, composition root (constructor injection)
  tasks/          one Task per adapter (load, prompt, score) + registry; everything below talks to this interface
  data/           generators per adapter (ledger, promql, jenkins, rca, k8s_fix) and the versioned example store
  train/          SFT, device + quant handling, Optuna sweeps, MLflow tracking/registry, eval-gated promotion
  evals/          checkers per adapter, generic eval runner (local HF, any OpenAI-compatible server), error analysis
  sandbox/        shop app manifests, fault injectors, health simulator, policy layer, kubectl subset, kind backend
  tools/          MCP servers (Kubernetes, Prometheus, Jenkins), cluster backends, embedding tool selection
  router/         embedding + logistic-regression router with `none` fallback and threshold
  orchestrator/   SRE diagnose → fix → verify pipeline with budgets, rollback and tracing; end-to-end eval
  serve/          API in front of vLLM (controllers / services / repositories / models), registry-backed serve plan,
                  demo page
configs/          YAML per adapter run and sweep (m1 configs generated from the sweep's best params)
scripts/          spike scripts, batch scripts per milestone, lock wrapper, live checks, serving bench
deploy/llm-d/     InferencePool + EPP + HTTPRoute; CUDA vLLM overlay and kind simulator overlay
docker-compose.yml  MLflow + Postgres; seeded Prometheus (profile promql, port 8190)
docs/             DESIGN.md, spike.md, PROGRESS.md (dated log), writeup.md
```

### Implementation notes (milestones 1–4)
- Every adapter is a `Task`; the trainer, sweep runner, eval runner and promotion gate take a task by injection.
- Datasets are versioned JSONL with a manifest (groups per split + sha256); splits are by template / phrasing /
  (fault, service) scenario, never by row.
- The sandbox models the shop app as real manifests whose busybox workloads check their own requirements, so the
  offline simulator and kind agree (checked by `scripts/m2/live_check.py`). Observations from both are rendered by
  the same function. Every write, offline or live, passes the policy layer.
- Reference outputs for the new adapters are rendered from the generator's ground truth (no frontier key, see
  PROGRESS.md). The general-model comparison runs through the gateway (`forge eval --reference --model <name>`)
  with the same prompts and checkers; reasoning models get `reasoning_effort: low` and 1024 extra tokens so hidden
  reasoning does not truncate the answer.

## 11. Milestones

0. **Spike (done)**: project skeleton, `ledger` data + checker, training harness, MLflow; base model chosen
   (Qwen3-1.7B); LoRA and QLoRA measured on MPS; vLLM-Metal serves base + 2 PEFT adapters per request.
1. **`ledger` properly, then `promql` and `jenkins-pipeline`**: frontier-model baseline in the eval runner; error
   analysis on `ledger`; Optuna sweeps on `ledger` (validation only, test scored once); preliminary LoRA vs. QLoRA
   table on MPS; eval of the registered `candidate` → promote to `champion`. Then the `promql` generator + seeded
   Prometheus checker and the `jenkins-pipeline` generator + lint/run checker, each with base vs. adapter vs. frontier.
2. **Sandbox, MCP tools, `rca` and `k8s-fix`**: kind sandbox with fault injection; Kubernetes, Prometheus and Jenkins
   MCP servers (existing ones evaluated first); embedding-based tool selection with recall@k, tokens saved and task
   accuracy (all vs. selected tools); SFT data by distillation; `rca` and `k8s-fix` adapters with their checks.
3. **Router and serving**: embedding router with `none` fallback and threshold; vLLM multi-LoRA serving the
   `champion` of each adapter from the registry; API with OpenTelemetry; llm-d manifests developed in kind.
4. **SRE orchestrator**: diagnose (`rca`) → fix (`k8s-fix`) → verify (`promql`) on one vLLM server, with budgets,
   timeouts, explicit failure handling and one trace per request; end-to-end eval on injected faults.
5. **CUDA run**: definitive QLoRA table, serving benchmarks (multi-LoRA vs. merged, llm-d routing vs. round-robin),
   GRPO for `k8s-fix`.
6. Demo UI, README results, write-up, portfolio site.

## 12. Open questions
- Answered by the spike: vLLM-Metal serves multi-LoRA (yes), bitsandbytes 4-bit on MPS (yes, 0.51), base model (Qwen3-1.7B).
- Which existing Kubernetes / Prometheus / Jenkins MCP servers are good enough (tool coverage, read-only mode,
  permission model), and how many tools do they expose in total.
- Does QLoRA on MPS lose quality against LoRA at equal steps (milestone 1 table)?
- How large the incident bundles get, and how to trim them to fit the context (8–16k tokens).
- GPU provider and budget for milestone 4.
