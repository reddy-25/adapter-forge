# Adapter Forge: design

One small open base model, several LoRA adapters each fine-tuned for a real engineering task, a router that picks the
adapter for a request, and multi-LoRA serving with vLLM, then llm-d on Kubernetes. Every adapter has an automatic,
verifiable eval and is compared against the base model and a prompted frontier model.

Status: design, nothing built yet. Numbers in this repo appear only after they are measured, with the hardware stated.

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
                 Optuna sweeps, LoRA / QLoRA     base vs. adapter vs. frontier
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
- Device chosen at runtime: `cuda` → `mps` → `cpu`. CUDA-only extras switch on when present: 4-bit QLoRA
  (`bitsandbytes`), flash-attention, vLLM rollouts for GRPO.
- Base model: a ~1.5–2B instruct model (Qwen family candidate) for iteration; 3–4B only if evals need it. Chosen in
  the spike (section 11) on speed and baseline quality.
- One YAML config per adapter run: base model, `quant: none | 4bit`, LoRA rank / alpha / dropout / target modules,
  learning rate and schedule, warmup, epochs, effective batch size, max sequence length, seed, dataset version.
- Chat template of the base model; loss on the assistant tokens only.

### LoRA vs. QLoRA
Same data, seed, rank and steps; only the base precision changes. Compare peak memory, time, tokens/s and eval score.
QLoRA adapters are evaluated on both the full-precision base and a 4-bit base. `bitsandbytes` on MPS is unreliable, so
the definitive table comes from a CUDA run; on the Mac, QLoRA runs only if the spike shows it works.

### Hyperparameter search
Optuna with an MLflow callback (each trial is a run). Search space: learning rate 5e-5–5e-4 (log), rank 8/16/32/64,
alpha 1× or 2× rank, dropout 0/0.05/0.1, target modules attention-only vs. all linear, 1–3 epochs with early stopping,
effective batch 8/16/32, cosine vs. linear schedule, 3–10% warmup.
Staged to fit a laptop: (1) broad search on `ledger` with short runs on a subset and pruning; (2) best 2–3 configs on the
other adapters, tuning only learning rate and rank; (3) full runs for the winners.

## 5. Tracking: MLflow

- Server in docker compose (Postgres backend, local or MinIO artifact store).
- Per training run: config, dataset version and hash, device, loss curves, system metrics, the adapter as an artifact.
- Per eval run: scores for base, adapter and frontier on the same test set; per-example results table as an artifact.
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
  API (`model` = adapter name). On the Mac via the community vLLM-Metal plugin if it supports multi-LoRA (spike);
  otherwise llama.cpp's multi-LoRA server locally, and vLLM on CUDA.
- llm-d on Kubernetes: inference gateway with adapter-aware and cache-aware routing in front of vLLM pods. Developed
  in kind (with its GPU-free simulator if it fits); real throughput numbers only from an NVIDIA run.
- A thin API in front: router → gateway, with OpenTelemetry traces (router decision, adapter, latency, tokens).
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
  data/           generators and loaders per adapter
  train/          SFT (and later GRPO) entry points, device + quant handling
  evals/          checkers per adapter, eval runner (base / adapter / frontier)
  router/         embedding classifier
  serve/          API in front of vLLM
configs/          YAML per adapter and sweep
sandbox/          kind configs, fault injectors, OTel Demo, Jenkins, Prometheus
deploy/           vLLM and llm-d manifests
docker-compose.yml  MLflow + Postgres (+ MinIO), Prometheus, Jenkins
docs/             DESIGN.md, writeup.md (when shipped)
```

## 11. Milestones

0. **Spike**: train a tiny PEFT LoRA adapter for `ledger` on MPS (measure speed), log it to MLflow, serve base + 2
   adapters with vLLM-Metal (or llama.cpp), check `bitsandbytes` 4-bit on MPS, pick the base model.
1. Harness + `ledger`, `jenkins-pipeline`, `promql` adapters with evals, LoRA vs. QLoRA, sweeps.
2. Sandbox adapters: `rca`, `k8s-fix` (SFT).
3. Router, vLLM multi-LoRA serving, llm-d manifests.
4. CUDA run: QLoRA table, serving benchmarks, GRPO for `k8s-fix`.
5. Demo UI, README results, write-up, portfolio site.

## 12. Open questions
- Does vLLM-Metal support multiple LoRA adapters per request? Does `bitsandbytes` 4-bit work on MPS?
- Base model choice (license, chat template, tool-calling format for `k8s-fix`).
- How large the incident bundles get, and how to trim them to fit the context (8–16k tokens).
- GPU provider and budget for milestone 4.
