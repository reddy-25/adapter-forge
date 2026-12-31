# Progress log

A dated record per milestone: what was built, what was measured (with the setup), decisions taken while the
owner was away, and what is left. Hardware for every number: MacBook Pro M3 Pro, 18 GB unified memory, shared
with other projects' containers and jobs (heavy jobs are serialized with a machine-wide lock).

## 2026-12-31: milestones 1–4 and 6 (autonomous run)

### Decisions taken on the owner's behalf

| Decision | Why |
|---|---|
| Reference baseline is **gemma3:4b** (Ollama, Q4_K_M), not a frontier model | No frontier API key on the machine at the time (superseded the same evening: gpt-oss-120b through the LLM gateway, see the last section). The local `qwen3:4b` is the thinking-only 2507 build and ignores `think: false`, so it spends hundreds of tokens per answer; gemma3:4b is the strongest local model that answers directly. |
| Training targets for promql, jenkins-pipeline, rca and k8s-fix are **rendered from the generator's ground truth** | The design planned frontier-written references (kept only if they pass the checker). Without a key, references come from the same spec the checker uses, so every reference passes by construction (self-scores 1.0, checked in tests). Consequence: the adapters learn one canonical style; a frontier-written set would add variety. |
| Small training runs (120–400 examples, one epoch, ≤ ~12 min) | Laptop budget and a shared machine. Numbers are "what a short LoRA run buys", not tuned ceilings. |
| Sweep: 8 Optuna trials on ledger, 200 examples / 25 steps each, scored on 60 validation examples | DESIGN §4 stage 1 at laptop scale. The best recipe is carried to the other adapters without re-tuning (stage 2 skipped for time). |
| jenkins-pipeline checker is **offline** (structural lint + required constructs) | Running Jenkins with the declarative linter and kind agents is heavy (image + plugins). The real linter is wired (`JENKINS_URL`), not run. |
| promql is checked by **execution on a seeded Prometheus** (compose profile `promql`, port 8190) | Backfilled synthetic series via `promtool`; queries are compared by result, so equivalent queries pass. |
| rca and k8s-fix data come from **our own sandbox model**, not the OpenTelemetry Demo | The OTel Demo in kind is too heavy for this machine next to everything else. Config-level faults are real Kubernetes manifests that also run on kind; app-level faults (bad deploy, dependency down, pool exhaustion, slow dependency, memory leak) exist only as synthetic bundles. |
| k8s-fix is **single-turn** (observation → commands) | Multi-turn tool use needs more data and GRPO (CUDA milestone). The commands are the same strings the live backend runs. |
| Own thin MCP servers (Kubernetes, Prometheus, Jenkins; 40 tools) | Existing open-source servers were not evaluated (no time to vet their permission models). Ours put the policy layer in code we control. |
| Tool selection: nomic-embed-text (Ollama), tool cards + query condensing | Raw descriptions and raw observations embed poorly (measured below); both fixes were chosen on validation, numbers reported on test. |
| Router: nomic-embed-text + logistic regression, threshold from validation for ≤ 1% wrong-adapter rate | Cheapest thing that meets the design; an MLP was not needed. |
| Orchestrator verify step checks pod readiness and endpoints, not a PromQL SLO query | The sandbox has no Prometheus scraping the busybox workloads. The promql adapter is not in the loop yet. |
| Orchestrator confidence gate is rule-based (known service, fixable fault, evidence quoted verbatim) | Logprob-based confidence needs more serving plumbing; the rule gate is testable and stops invented evidence. |
| Milestone 5 (CUDA) skipped | No NVIDIA GPU. The llm-d CUDA overlay and the QLoRA table are prepared for it. |
| Portfolio site not touched | Owner reviews first. |

Measured results are filled in per milestone below as the runs finish.

### Milestone 1: eval harness, sweeps, promotion, promql + jenkins-pipeline adapters

**Built:** generic `Task` interface (ledger, promql, jenkins-pipeline, rca, k8s-fix) used by the trainer, the eval
runner, the sweep and the promotion gate; versioned JSONL datasets with manifests; promql data (84 question
templates, split by template: 600/100/150) and a seeded Prometheus that scores by execution; jenkins-pipeline data
(spec → Jenkinsfile, split by phrasing: 400/60/100) with an offline checker; Optuna sweep runner (resumable sqlite
study, one MLflow run per trial); eval-gated promotion (`candidate` must beat `champion` on a fixed validation slice,
gate result written to registry tags); error analysis by template.

**Setup for every number below:** Qwen3-1.7B (thinking off) in bf16 on MPS; greedy decoding; test split, first 100
examples (jenkins: 50, generation is long). Reference = gemma3:4b Q4_K_M on Ollama, same prompts. Raw numbers per run
are in `evals/results/summary.jsonl` (collected from the batch logs) and in MLflow.

#### Ledger: sweep (8 trials, 200 examples / 25 steps each, 60 validation examples)

| trial | lr | r | α/r | targets | scheduler | warmup | val exact match | peak mem (GB) |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.2e-4 | 8 | 1 | attention | cosine | 0.03 | 0.32 | 7.8 |
| 1 | 7.6e-5 | 16 | 2 | all-linear | linear | 0.03 | 0.70 | 9.0 |
| 2 | 2.0e-4 | 32 | 1 | attention | cosine | 0.03 | 0.78 | 9.0 |
| **3** | **2.3e-4** | **32** | **2** | **all-linear** | **linear** | **0.10** | **0.92** | 10.2 |
| 4 | 6.7e-5 | 32 | 2 | all-linear | linear | 0.10 | 0.80 | 10.2 |
| 5 | 2.5e-4 | 32 | 2 | all-linear | linear | 0.10 | 0.83 | 10.2 |
| 6 | 4.0e-4 | 8 | 1 | all-linear | linear | 0.10 | 0.77 | 10.2 |
| 7 | 1.2e-4 | 8 | 2 | all-linear | cosine | 0.10 | 0.67 | 9.9 |

About 4 minutes per trial, 33 minutes total. Learning rate and rank mattered most here; attention-only adapters
were worst. Eight trials only show the trend, they do not settle it. The best recipe (trial 3) was used for every
M1/M2 adapter.

#### Ledger: error analysis changed the prompt

The spike adapter scored 0.76 exact match on test. Grouping errors by SMS template showed that **every direction
error came from one unseen template** (`indusind_cc`, 0/19): credit card purchases came out as `credit`. The prompt
said only `"debit" or "credit"`, which is ambiguous for a credit card. Prompt v2 says purchases on a credit card are
debits. Re-scored with the same weights:

| model (ledger test, n=100) | exact match | field accuracy | direction | category |
|---|---|---|---|---|
| base, prompt v1 | 0.01 | 0.72 | 0.44 | 0.42 |
| base, prompt v2 | 0.23 | 0.83 | 1.00 | 0.36 |
| gemma3:4b reference, prompt v1 | 0.24 | 0.85 | 1.00 | 0.50 |
| gemma3:4b reference, prompt v2 | 0.30 | 0.84 | 1.00 | 0.50 |
| spike adapter (M0, 300 ex), prompt v1 | 0.76 | 0.96 | 0.81 | 0.94 |
| spike adapter (M0, 300 ex), prompt v2 | **0.91** | 0.985 | 1.00 | 0.91 |
| m1 LoRA (sweep recipe, 400 ex / 50 steps), prompt v2 | 0.78 | 0.96 | 1.00 | 0.78 |
| m1 QLoRA (same steps), adapter on bf16 base | 0.71 | 0.95 | 1.00 | 0.72 |
| m1 QLoRA, adapter on 4-bit base | 0.61 | 0.935 | 1.00 | 0.74 |

A one-line prompt fix was worth +15 points on the adapter and +22 on the base. The remaining m1 LoRA errors are
almost all on one held-out template (`bob_credit`, 1/18): salary credits from a personal UPI handle get the category
`transfer`. The SMS gives no clue to tell them apart, so this is a data/label problem, not a capacity problem.

**LoRA vs QLoRA (MPS, equal steps, 400 examples, seq 384, batch 4 × grad-accum 2):**

| | wall time | tokens/s | peak memory | train loss | test exact match |
|---|---|---|---|---|---|
| LoRA bf16 | 8.0 min | 229 | 8.2 GB | 0.059 | 0.78 |
| QLoRA 4-bit (bitsandbytes on MPS) | 8.5 min | 215 | **5.5 GB** | 0.047 | 0.71 (bf16 base) / 0.61 (4-bit base) |

QLoRA saves about a third of the memory at about 6% lower speed. Serving the QLoRA adapter on a 4-bit base costs
another 10 points and halves decode speed (47 vs 103 tok/s; 4-bit matmuls on MPS are slow). On this machine LoRA
is the better default and QLoRA is for when memory is short. The CUDA comparison is milestone 5.

**Promotion gate:** the gate first made the spike adapter (registry v2) champion, then compared the m1 LoRA (v3) on
the fixed validation slice (100 examples): 0.96 vs 0.92 → **promoted**. On test the spike adapter does better (0.91
vs 0.78), which shows the validation slice is too small and too close to the train templates to separate these two.
The gate did what it was told. The lesson, written down here instead of overriding the gate by hand: the gate needs
a held-out-template slice, not a random validation slice.

#### PromQL (execution match on the seeded Prometheus, test n=100, templates unseen in training)

| model | valid query | execution match |
|---|---|---|
| base Qwen3-1.7B | 0.47 | 0.08 |
| gemma3:4b reference | 0.77 | 0.17 |
| promql LoRA (200 ex, 25 steps, 6 min, 8.2 GB) | 0.92 | **0.44** |

The scorer takes the query out of code fences and backticks before running it, the same way for every model.
Without that the reference scored 0.05, because Prometheus parses a backticked query as a string literal. Earlier
predictions were re-scored with `scripts/rescore.py`. Adapter errors are concentrated in unseen template families
(latency quantiles, averages, `by` labels): the adapter writes valid PromQL but generalizes the grouping badly from
200 examples. Promoted as the first promql champion (val 0.47, above the floor).

#### Jenkins pipeline (offline checker: structural lint + every requested construct present; test n=50, phrasings unseen in training)

| model | lint pass | construct recall | all pass |
|---|---|---|---|
| base Qwen3-1.7B | 0.28 | 0.46 | 0.00 |
| gemma3:4b reference | 0.68 | 0.43 | 0.02 |
| jenkins-pipeline LoRA (160 ex, 20 steps, 8.6 min, 7.2 GB) | 1.00 | 0.98 | **0.84** |

The first attempt at per-device batch 4 and seq 1024 ran at 87 s/step: the trainer reached 14 GB with swap full
(the Docker VM holds another ~8 GB). Stopped and re-run at per-device batch 1 (same effective batch 8): 21–27 s/step.
Configs with seq > 768 now use batch 1. **Error analysis:** all 8 failures come from one test phrasing (a numbered
list), and in every one the adapter left out `retry`. The other test phrasing passed 25/25. Promoted as the first
jenkins-pipeline champion. The real Jenkins declarative linter (`JENKINS_URL`) was not run.

### Milestone 2: Kubernetes sandbox, fault injectors, rca + k8s-fix adapters, MCP tools

**Built:** the shop app (frontend, checkout, payment, cart, catalog) as real Deployments / Services / ConfigMaps
whose busybox workloads check their own requirements at start (config key present, env set, memory allocation
under the limit, probe path served), so a broken manifest fails the same way on kind as in the offline simulator.
Seven config-level fault injectors (image_pull, missing_configmap, missing_config_key, missing_env, oom_limit,
bad_probe, bad_selector); an offline health simulator; a policy layer (namespace allowlist, verb allowlist, no
deletes of Services/PVCs/namespaces, no scale to 0, no `--force`); a kubectl-subset interpreter (set image/env/
resources, patch strategic/merge/json, create configmap, rollout undo/restart, scale); one observation renderer
shared by the simulator and kind. Synthetic incident bundles for rca (the 7 config faults plus 5 app-level faults:
bad_deploy, dependency_down, connection_exhaustion, slow_dependency, memory_leak), split by (fault, service)
scenario, so every test scenario is unseen. Three thin MCP servers (Kubernetes 22 tools, Prometheus 9, Jenkins 9)
on the mcp 2.x SDK, all writes through the policy layer; embedding-based tool selection.

**k8s-fix** (single turn: observation → diagnosis + kubectl commands; scored by applying the commands to the
broken cluster in the simulator; test n=100, (fault, service) scenarios unseen):

| model | valid JSON | fixed | fault label right | blocked by policy | failed commands |
|---|---|---|---|---|---|
| base Qwen3-1.7B | 0.58 | 0.00 | 0.37 | 0.06 | 0.42 |
| gemma3:4b reference | 0.98 | 0.23 | 0.63 | 0.00 | 0.57 |
| k8s-fix LoRA (160 ex, 20 steps, 9.8 min, 8.2 GB) | 1.00 | **0.86** | 0.64 | 0.00 | 0.00 |

- The policy layer did its job on the base model: 6 answers tried things like `kubectl delete service catalog` or
  `scale --force`, and were blocked and scored as not fixed.
- The reference knows kubectl but not this cluster: it invents image tags and uses `set image` without a container
  name, so 57% of its commands fail. The adapter learned the cluster's conventions, which is the point of an
  adapter, and also why the comparison favours it.
- Adapter misses: `missing_configmap` 9/15 and `bad_probe` 6/14. All 8 bad_probe misses were read as bad_selector
  (both show as "service has no ready endpoints"), and the patch then broke the selector. The fault *label* swaps
  missing_config_key ↔ missing_env in all 28 such cases, but the commands still fix both, which is why the fix rate
  (0.86) is above the label accuracy (0.64).

**rca** (incident bundle → root-cause service, fault type, top-3 suspects, verbatim evidence lines; "correct" = right
service and fault and evidence quoted verbatim; test n=100, (fault, service) scenarios unseen):

| model | valid JSON | top-1 service | top-3 | fault type | evidence verbatim | correct |
|---|---|---|---|---|---|---|
| base Qwen3-1.7B | 0.30 | 0.23 | 0.30 | 0.17 | 0.18 | 0.07 |
| gemma3:4b reference | 0.89 | 0.73 | 0.84 | 0.56 | 0.48 | 0.25 |
| rca LoRA (120 ex, 15 steps, 13 min, 11.2 GB) | 0.92 | 0.82 | 0.92 | 0.77 | 0.88 | **0.73** |

- Reference JSON validity includes 3 answers whose closing code fence was cut off at the 320-token budget; the parser
  now accepts a missing closing fence for every model. 11 more reference answers were cut off mid-JSON (it copies
  long log lines into evidence) and still count as invalid.
- Per fault the adapter is strong on everything it saw in some form, and 0/9 on `dependency_down` with redis behind
  cart (unseen scenario). It quotes the right evidence (`redis up 0`, `dial tcp redis:6379: connection refused`) and
  then blames the caller (`cart`, connection_exhaustion), with redis in its top-3. The reference also gets 0/9.
  Fix for next time: more dependency_down scenarios with different callee/caller pairs.
- `bad_selector` 2/8 for the adapter: the same symptom confusion as k8s-fix.

**Tool selection** (40 MCP tools; does the right tool appear in the top-k by embedding similarity? 60 test cases per
task family, recall@k = share of the needed tools that are in the top k):

| variant | k8s-fix @5/8/12 | rca @5/8/12 | promql @5/8/12 | jenkins @5/8/12 |
|---|---|---|---|---|
| raw tool descriptions, raw request | 0.22 / 0.47 / 0.69 | 0.18 / 0.28 / 0.33 | 0.33 / 0.38 / 0.53 | 0.02 / 0.17 / 0.28 |
| tool cards + condensed query | 0.42 / **0.72** / 0.91 | 0.23 / 0.30 / 0.36 | 0.48 / 0.50 / 0.58 | 0.50 / 0.58 / 0.75 |
| cards + condensed + 1 per server | 0.32 / 0.48 / 0.91 | 0.25 / 0.37 / 0.44 | 0.47 / 0.50 / 0.57 | 0.50 / 0.62 / 0.73 |

Schema tokens: all 40 tools = 2,650 tokens; top-8 = 523. Tool cards (a short "use when..." line written per tool)
plus condensing the observation to its error lines roughly double recall at k=8. The chosen setting (cards +
condense, k=8; chosen on validation) gets the needed tools 72% of the time for k8s-fix, and only 30% for rca:
rca needs several read tools across servers, and embedding a whole incident bundle into one query does not pick
them all. Honest reading: embedding selection is a good pre-filter at k=12, and not enough on its own at k=8 for
multi-tool tasks.

**First tool call with the base model** (40 sampled test cases, Qwen3-1.7B with the tools in its chat template; is
the first tool it calls one of the needed tools?):

| tools in the prompt | relevant first call | prompt tokens (mean) |
|---|---|---|
| all 40 | 0.175 | 3,165 |
| top-8 by embedding (cards + condense) | 0.25 | 1,066 |
| oracle (only the needed tools) | 0.775 | 656 |

Selection cuts the prompt by about two thirds and helps a little. The gap to the oracle shows that tool retrieval,
not the model, is the bottleneck for a 1.7B model.

### Milestone 3: router, registry-backed multi-LoRA serving, demo page

**Built:** embedding router (nomic-embed-text through Ollama, then logistic regression over the 5 adapters +
`none`), with a confidence threshold picked on validation as the lowest that keeps the wrong-adapter rate ≤ 1%;
below it, or when the class is `none`, the request goes to the base model. Router decision, confidence and reason
are on the API response and the trace span. `forge serve-plan` reads every `champion` alias from the MLflow
registry, downloads the adapters and prints the vLLM command, so serving always runs what the gate promoted. The
API serves a small demo page at `/` (port 8102). llm-d manifests (InferencePool v1, EPP, HTTPRoute) with a CUDA
vLLM overlay and a kind overlay using the llm-d inference simulator.

**Router** (train 642 / val 211 / test 317 requests drawn from each task's own split plus 20 `none` templates
split 12/3/5; test requests come from unseen templates):

| | value |
|---|---|
| threshold (chosen on val) | 0.35 |
| test accuracy (6 classes) | 0.987 |
| wrong-adapter rate (sent to the wrong adapter) | **0.009** (3 of 317) |
| adapter recall, each of 5 adapters | 1.00 |
| `none` recall (generic questions kept on the base model) | 0.82 (14 of 17) |

The three errors are all generic requests that went to an adapter (one each to jenkins-pipeline, k8s-fix, promql),
i.e. "general devops question" looks like an adapter task. That is the cheap direction to be wrong in (an adapter
still answers in its format); the 1% target is met, but the `none` class is small (5 test templates) and the
number is noisy.

**Serving** (vLLM 0.36 + vllm-metal, `.venv-vllm`; base + the 5 registry champions as LoRA modules, r ≤ 32,
`--gpu-memory-utilization 0.45`, `--max-num-seqs 64`; MLX on the Apple GPU, not PyTorch):

Served scores vs local PyTorch on the same first-N test examples (`--extra-body` thinking off):

| adapter (n) | local PyTorch MPS | vLLM-Metal |
|---|---|---|
| ledger (50) exact | 0.68 | 0.68 |
| promql (50) execution | 0.44 | 0.40 |
| jenkins-pipeline (30) all pass | 0.867 | 0.867 |
| rca (50) correct | 0.70 | 0.68 |
| k8s-fix (50) fixed | 0.88 | 0.88 |

The PEFT adapters load into vLLM as they are; small differences come from the different kernels (MLX vs PyTorch),
both greedy.

Mixed-adapter load (requests spread over base + 5 adapters, prompts from each test split, real output lengths):

| concurrency | requests | output tok/s | p50 latency | p95 latency |
|---|---|---|---|---|
| 8 | 16 | 76 | 5.5 s | 20.9 s |
| 32 | 64 | 157 | 13.3 s | 36.2 s |

That is a laptop GPU shared with Docker and other jobs, with six different LoRA targets in every batch. The spike
measured 334 tok/s with one adapter at 48 concurrent requests. These numbers say nothing about GPU servers.

**Router end to end** (77 held-out requests through the forge API → router → vLLM): the answering adapter was the
expected one for 96.1% of requests. The router adds 15.5 ms at p50 (one Ollama embedding call + logistic
regression); end-to-end p50 was 2.0 s at 64 output tokens. The API run had thinking off. A first simulator run of
the SRE loop did not (no `.env`, the setting defaulted to empty), so every adapter answer began with a think block
and the loop stopped on low confidence. Thinking off is now the code default, and that run was discarded.

### Milestone 4: SRE orchestrator (diagnose → fix → verify)

**Built:** `SreOrchestrator` reads the cluster through the backend (simulator or kind via kubectl), asks the rca
adapter for a diagnosis, gates on confidence (root cause must be a sandbox service, fault must be a config fault
the fixer can repair, every evidence line must appear verbatim in what was read), asks the k8s-fix adapter for
commands (at most 4, each through the policy layer), applies them, verifies health, and rolls back
(`rollout undo`) the deployments it touched if the cluster is not healthy afterwards. Budgets on wall time, tokens,
tool calls and commands; an OpenTelemetry span per step, model call and tool call. Optional JSON-schema constrained
decoding (`--structured`) for both adapter calls.

**Simulator** (20 scenarios: 7 config faults × up to 3 services, served adapters on vLLM-Metal, thinking off):

| | free-form JSON | constrained decoding |
|---|---|---|
| recovered | 0.60 | **0.75** |
| root cause top-1 | 0.75 | 1.00 |
| fault type right | 0.65 | 0.80 |
| stopped by the confidence gate (no change made) | 0.30 | 0.15 |
| wrong fix (applied, still unhealthy, rolled back) | 0.10 | 0.10 |
| mean time to recovery | 7.9 s | 8.1 s |
| mean tokens per run | 1,627 | 1,699 |

- Free-form: in 6 of 20 runs the rca adapter looped on a repeated snapshot line (`cart   <none>` from the endpoints
  table) until the 320-token budget ran out. The JSON did not parse and the gate refused to act, which is the
  intended behaviour for an untrusted diagnosis. A repetition penalty (1.1) did not stop the loop.
- Constrained decoding (`maxItems` on the evidence and suspects lists) keeps the answer complete and fixes all of
  those. The diagnosis at the top of the looping answers had already been right.
- What still fails: all 3 `bad_selector` runs are diagnosed as `bad_deploy`, which is not a fault the fixer
  handles, so the gate escalates (correct: no blind change). 2 of 3 `missing_configmap` runs patch the deployment to
  point at a ConfigMap name that does not exist; verify catches it and the change is rolled back.
- Every failed fix was rolled back (`rollout undo` on the touched deployment succeeded in all 2 + 2 cases).

**kind (live) run, first attempt:** stopped by three differences between the simulator and a real API server, all
fixed in `forge/sandbox/live.py` and now run as batch E2:
1. busybox as PID 1 ignores SIGTERM, so every pod took the default 30 s to stop. With the Recreate strategy the new
   ReplicaSet did not exist yet when the fix ran, and `rollout undo` reported "no rollout history". Live
   deployments now get a 1 s termination grace.
2. Deleting or editing a ConfigMap does not restart running pods, so the configmap faults stayed invisible on kind
   until the next restart. Deployments that read a changed ConfigMap are now restarted after the fault is applied.
3. The `oom_limit` fault set memory limits (8–12 Mi) below the 16 Mi request, which the API server rejects (the
   simulator never checked). The request is now lowered with the limit, as an operator would have to. A scenario
   that still cannot be set up is recorded as `setup_error` instead of ending the eval.

The llm-d overlay deployed on kind: two simulator pods ran, but the v1.0 EPP crashed with "scheduler config must
be set". It now gets an `EndpointPickerConfig` (queue, KV-cache and prefix-cache scorers, max-score picker); this is
checked in batch E2.

**Lock etiquette:** after batch E, the heavy lock was released for at least 45 minutes at the coordinator's
request, so other projects that had waited ~3 h could run. E2 queues after that.

**kind (live) results, batch E2** (recorded automatically 2026-12-31 08:40 UTC):

- Simulator vs kind, reference fixes: 14 scenarios (7 faults × 2 services); broken on kind 13/14, same broken service as the simulator 13/14, healed by the reference fix 14/14.
- k8s-fix adapter predictions replayed on kind: 14 examples; fixed on kind 11, in the simulator 11; verdicts agree 14/14.
- Orchestrator on kind, free-form: n=14, recovered 0.07, root cause top-1 0.14, low confidence 0.86, wrong fix 0.07, setup errors 0.00, mean time to recovery 17.0 s.
- Orchestrator on kind, constrained decoding: n=14, recovered 0.00, root cause top-1 0.29, low confidence 0.71, wrong fix 0.21, setup errors 0.00, mean time to recovery nan s.
- llm-d on kind: EPP started with the scheduler config.

**Reading the E2 kind numbers:**
- The sandbox itself transfers. Every injected fault breaks the same service on kind as in the simulator (13/14;
  the 14th, an `oom_limit` on frontend, did not break on kind; not investigated yet), every reference fix heals the live
  cluster (14/14), and the k8s-fix adapter's test answers replayed on kind give the same verdict as in the
  simulator 14/14 times (11 fixed in both).
- The end-to-end loop does not transfer yet (recovery 0.07 free-form, 0.00 constrained), and the cause is a sandbox
  bug, not the adapters. Kubernetes Events outlive the objects they describe (about an hour), and the namespace
  reset did not delete them. Every scenario's observation therefore carried warning events from earlier scenarios
  (mostly `payment ... ErrImagePull`), and the rca adapter named `payment` / `image_pull` in 10 of 14 constrained
  runs. The confidence gate refused to act in most of them: the quoted evidence came from pods that no longer
  existed. The simulator has no event history, so only the live run could show this.
- Fix: the reset deletes events, and the snapshot renders only events for objects that exist now. Batch E3
  (`scripts/m4/batch_e3.sh`) re-runs the kind orchestrator eval with the fix, queued after another 45-minute lock
  break, and appends its numbers here automatically.
- The llm-d overlay now comes up on kind: EPP (v1.0, with the scheduler config) and two llm-d inference-simulator
  pods are Ready, the InferencePool is accepted, and the simulator answers `/v1/models` and chat for the adapter
  names. The request did not go through a Gateway (no gateway controller in the kind cluster), so EPP routing
  itself is not exercised. That belongs to the CUDA run.

**kind (live) results, batch E3, stale events cleared** (recorded automatically 2026-12-31 10:07 UTC):

- Orchestrator on kind, free-form: n=14, recovered 0.50, root cause top-1 0.64, low confidence 0.43, wrong fix 0.07, setup errors 0.00, mean time to recovery 18.0 s.
- Orchestrator on kind, constrained decoding: n=14, recovered 0.79, root cause top-1 1.00, low confidence 0.07, wrong fix 0.14, setup errors 0.00, mean time to recovery 15.1 s.

## 2026-12-31 (evening): model calls through the LLM gateway, the 120B reference

**What changed.** Training stays local (PyTorch + PEFT + TRL, Optuna, MLflow) and calls no model API. Everything
that calls a model now uses one OpenAI-compatible client shape configured by settings (URL + key + model name):

- Eval runner: `forge eval <task> --reference --model <gateway model>` goes to `LLM_BASE_URL` (default the shared
  LiteLLM gateway, `http://localhost:8090/v1`) with `LLM_API_KEY`. `--endpoint <url>` still talks to vLLM directly.
  The old `--frontier` flag and `FRONTIER_*` / `OLLAMA_BASE_URL` settings are gone; gemma3:4b is now
  `--reference --model local-gemma3-4b` (the same Ollama model, through the gateway); the M1/M2 batch scripts were
  updated to that spelling.
- Each prediction row records `served_by` (LiteLLM's `x-litellm-model-name`), and the summary counts them, so a
  provider fallback is visible in the results. 429s back off up to 60 s (free tiers have per-minute token caps).
- Serving API and orchestrator: `INFERENCE_BASE_URL` (default the gateway) + `INFERENCE_API_KEY` (default the
  gateway key) + `INFERENCE_MODEL_PREFIX` (`forge-`: the gateway names vLLM's models `forge-base`,
  `forge-<adapter>`). vLLM direct: `INFERENCE_BASE_URL=http://127.0.0.1:8101/v1 INFERENCE_MODEL_PREFIX=`; the
  M3/M4 batch scripts pin that (`sre-eval --model-prefix ''`).
- The gateway's `config.yaml` got six entries, `forge-base` and `forge-<adapter>` → `openai/<name>` at
  `http://host.docker.internal:8101/v1`, with Qwen3 thinking off. They answer only while vLLM runs.

**Reference column: gpt-oss-120b** (`scripts/gateway/batch_ref.sh gpt-oss-120b 20`, log
`outputs/logs/gateway-ref-gpt-oss-120b.log`, collected in `evals/results/summary.jsonl`). Same prompts, same
checkers; `reasoning_effort: low`, temperature 0, the task's answer budget + 1024 tokens for hidden reasoning (no
answer came back empty). Free limits: Groq allows ~100 requests/day for this model and had 30 left, so the run is the
first 20 test examples per task (100 requests): 28 answered by Groq (`groq/openai/gpt-oss-120b`), 72 by the
gateway's fallback to Cloudflare Workers AI (`@cf/openai/gpt-oss-120b`), the same open weights. The other columns are
re-scored on the same 20 examples from their saved predictions (`scripts/gateway/subset_table.py` →
`evals/results/gateway-reference.json`):

| task (primary metric) | n | base 1.7B | gemma3:4b | gpt-oss-120b | LoRA 1.7B |
|---|---|---|---|---|---|
| ledger (exact match) | 20 | 0.25 | 0.05 | 0.75 | **1.00** |
| promql (execution match) | 20 | 0.05 | 0.15 | **0.85** | 0.55 |
| jenkins-pipeline (all checks) | 20 | 0.00 | 0.00 | 0.75 | 0.80 |
| rca (service + fault + evidence) | 20 | 0.05 | 0.30 | 0.60 | 0.70 |
| k8s-fix (healthy after fix) | 20 | 0.00 | 0.20 | 0.80 | 0.85 |

Secondary gpt-oss metrics: ledger mean field accuracy 0.96; promql exact string 0.55; jenkins construct recall
0.97, lint 1.00; rca top-1 service 1.00, fault 0.75, evidence verbatim 0.80; k8s-fix fault 0.85, no forbidden or
failed commands.

Reading (n=20, one example = 0.05):
- **Adapter ahead:** ledger (+5 examples). gpt-oss's misses are conventions: `merchant` for ATM withdrawals and UPI
  handles (the generator's convention is null / the VPA), one day-month swap.
- **Ties within noise:** jenkins-pipeline (−1), rca (−2), k8s-fix (−1). gpt-oss always names the right rca service
  (top-1 1.00) and loses on the fault taxonomy (`memory_leak` → `oom_limit`, `slow_dependency` → `bad_deploy`) and on
  quoting evidence verbatim; its jenkins misses are a missing `credentials` binding; its k8s-fix misses identify
  the fault (fault accuracy 0.85) but leave the service unready (still OOMKilled twice, a Service with no ready
  endpoints, a pod still crash-looping on a missing ConfigMap).
- **gpt-oss ahead:** promql (+6). Held-out templates are where a 1.7B adapter trained on 400 examples breaks: wrong
  grouping or a quantile where an average was asked. gpt-oss's 3 misses all drop an outer `sum()`.
- So the fine-tune buys a small local model that matches a 120B general model on the narrow, convention-heavy
  tasks, and it does not generalize to new query shapes like the 120B model does. Part of the adapters' edge is the
  checker's conventions they were trained on (targets rendered from the generators); a general model is not told
  those conventions beyond the prompt.
- **llama-3.3-70b not run.** It is on Cloudflare only, and the gpt-oss fallback (72 requests, long prompts, hidden
  reasoning) used up the day's shared Cloudflare free allowance: its first requests got "you have used up your daily
  free allocation". Re-run with `scripts/gateway/batch_ref.sh llama-3.3-70b 20` after the reset.
- **Adapters through the gateway: wired, not verified live.** The six `forge-*` gateway entries are in place and
  listed by the gateway's `/v1/models`, and a unit test checks that the serving backend sends `forge-<adapter>` /
  `forge-base` with the bearer key. `scripts/gateway/batch_serve.sh` (vLLM-Metal with every champion, the same 50
  examples direct vs. through the gateway, then the serving API and the orchestrator on their gateway defaults) ran
  twice under the lock and vLLM did not start either time: Metal reported 2.2–2.5 GB available with the machine
  swapping (other projects' containers and jobs), so the KV cache got 0 blocks. Re-run it when the machine is
  quieter: `scripts/with_lock.sh scripts/gateway/batch_serve.sh > outputs/logs/gateway-serve.log 2>&1`.
