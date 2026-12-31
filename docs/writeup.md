# Adapter Forge: what five small LoRA adapters buy on a laptop

One 1.7B base model, five LoRA adapters for engineering tasks, an embedding router in front, multi-LoRA serving
with vLLM, and an SRE loop (diagnose → fix → verify) on a Kubernetes sandbox. Everything was trained, evaluated and
served on a MacBook Pro M3 Pro with 18 GB of unified memory, shared with other projects. Every number here comes
from a command in this repo; raw results are in `evals/results/` and the dated log is in
[PROGRESS.md](PROGRESS.md).

## Setup

- **Base:** Qwen3-1.7B, thinking off, bf16 on PyTorch MPS. Greedy decoding everywhere.
- **Adapters:** LoRA r=32, α=64, all linear layers, lr 2.3e-4 with linear decay and 10% warmup (from an 8-trial
  Optuna sweep on one adapter), one epoch over 120–400 examples, 15–50 optimizer steps, 6–13 minutes each.
- **References:** gemma3:4b (Q4_K_M) on Ollama, and gpt-oss-120b on free hosted tiers (Groq, falling back to
  Cloudflare Workers AI) through a LiteLLM gateway, with the same prompts and checkers. The free limits allowed the
  first 20 test examples per task for gpt-oss-120b; the 1.7B-vs-120B comparison below uses those 20 for every model.
- **Tests:** every test split holds out whole templates, phrasings or (fault, service) scenarios that never appear
  in training. Each checker is automatic: execution on a real Prometheus, a structural Jenkinsfile linter, cluster
  health after applying the commands, verbatim evidence lines.
- **Training targets** for four of the five adapters are rendered from the generator's ground truth, not written
  by a frontier model (no key). The adapters learn one canonical style, which helps their scores against the
  reference on conventions such as label names and image tags. The tables point out where that matters.

## Results (test splits, unseen templates / scenarios)

| adapter | metric | base 1.7B | gemma3:4b | LoRA 1.7B |
|---|---|---|---|---|
| ledger (SMS → JSON), n=100 | exact match | 0.23 | 0.30 | **0.91** (spike) / 0.78 (sweep recipe) |
| promql, n=100 | execution match | 0.08 | 0.17 | **0.44** |
| jenkins-pipeline, n=50 | lint + all constructs | 0.00 | 0.02 | **0.84** |
| rca, n=100 | service + fault + verbatim evidence | 0.07 | 0.25 | **0.73** |
| k8s-fix, n=100 | cluster healthy after the commands | 0.00 | 0.23 | **0.86** |

**1.7B adapter vs. 120B general model** (first 20 test examples per task, every model on the same 20; gpt-oss-120b
via Groq / Cloudflare Workers AI, `reasoning_effort: low`):

| adapter | base 1.7B | gemma3:4b | gpt-oss-120b | LoRA 1.7B |
|---|---|---|---|---|
| ledger | 0.25 | 0.05 | 0.75 | **1.00** |
| promql | 0.05 | 0.15 | **0.85** | 0.55 |
| jenkins-pipeline | 0.00 | 0.00 | 0.75 | 0.80 |
| rca | 0.05 | 0.30 | 0.60 | 0.70 |
| k8s-fix | 0.00 | 0.20 | 0.80 | 0.85 |

At n=20 jenkins-pipeline, rca and k8s-fix are ties. The adapter wins on ledger, where gpt-oss misses the generator's
merchant conventions, and loses on promql, where held-out query templates break the 1.7B adapter but not the 120B
model. The adapters' edge on the convention-heavy tasks is partly learned conventions, not general skill.

Ledger numbers use prompt v2 (see below). Router: 98.7% accuracy over 6 classes, 0.9% wrong-adapter rate.

## Five things worth knowing

**1. Error analysis beat hyperparameter search.** The ledger spike adapter scored 0.76. Grouping its errors by SMS
template showed that every direction error came from one unseen credit card template: a purchase on a credit card
came out as `credit`. One sentence in the prompt ("purchases on a credit card are debits") moved the same weights to
0.91, and the base model from 0.01 to 0.23. The adapter trained with the 8-trial sweep's best recipe scored 0.78,
below the untuned spike adapter: the sweep tuned on validation templates, and the test templates differ.

**2. The promotion gate promoted the worse adapter, and that was the gate's fault, not the adapter's.** The gate
compares candidate and champion on a fixed validation slice. The sweep-recipe adapter beat the spike adapter there
(0.96 vs 0.92) and was promoted, but on test (unseen templates) the spike adapter is better (0.91 vs 0.78). The
validation slice shares templates with training, so it cannot measure what test measures. A gate needs a
held-out-template slice of its own. I left the gate's decision in place and wrote this down instead of overriding
it by hand.

**3. QLoRA on a Mac saves memory and costs accuracy and speed.** At equal steps: LoRA 8.2 GB peak, 229 tok/s;
QLoRA (bitsandbytes 4-bit on MPS) 5.5 GB, 215 tok/s. The QLoRA adapter scored 0.71 on a bf16 base and 0.61 on the
4-bit base it was trained against, which also decodes at half the speed (47 vs 103 tok/s). With 18 GB, LoRA is the
default and QLoRA is for when memory runs out. The CUDA comparison is future work.

**4. Adapters fail where the training data had a gap, and the failures are easy to read.** The rca adapter gets
0/9 on "redis is down, seen from cart" (a scenario it never saw). It quotes exactly the right evidence (`redis up 0`,
`dial tcp redis:6379: connection refused`) and still blames the caller. The k8s-fix adapter reads a broken readiness
probe as a broken Service selector (both show up as "no ready endpoints") and then patches the selector. The PromQL
adapter writes valid queries for unseen question families but groups by the wrong labels. Each gap is a data fix,
not a model-size fix.

**5. Tool retrieval, not the model, is the bottleneck for small-model tool use.** With all 40 MCP tools in the
prompt (2,650 schema tokens), the base model calls a relevant tool first 17.5% of the time. With the top 8 by
embedding similarity it is 25%, with a third of the prompt. With only the needed tools (oracle) it is 77.5%.
Short "use when..." tool cards and condensing the observation to its error lines roughly doubled recall@8, but
multi-tool tasks like RCA still get only 30% of their tools in the top 8.

## Serving and the SRE loop

**Serving.** `forge serve-plan` reads every `champion` alias from the MLflow registry and starts vLLM (vllm-metal on
the Mac) with the base plus all five adapters as LoRA modules. The PEFT adapters load as they are. Served scores
match local PyTorch on the same examples (ledger 0.68 / 0.68, k8s-fix 0.88 / 0.88, jenkins 0.867 / 0.867, rca 0.68
vs 0.70, promql 0.40 vs 0.44). Mixed traffic over six targets reached 157 output tok/s at 32 concurrent requests
(p95 36 s) on a laptop GPU shared with Docker. Through the API, the router picked the expected adapter for 96% of
held-out requests and added 15 ms at p50.

**SRE loop.** On 20 injected faults in the simulator, the loop (rca adapter → confidence gate → k8s-fix adapter →
policy → apply → verify → rollback) recovered 60% of incidents with free-form JSON and 75% with JSON-schema
constrained decoding. The difference has one cause: on cluster snapshots unlike its training bundles, the rca
adapter sometimes repeats one line until its token budget is gone. Its diagnosis was right, but the JSON never
closed. Bounding the evidence list with a schema fixed every case, and a repetition penalty fixed none. The gate
stopped the loop from acting in every run where the diagnosis was untrusted, and both wrong fixes were rolled back.
Two problems showed up only when the loop met kind: busybox ignores SIGTERM, so pods took 30 s to stop and
`rollout undo` found no history yet; and deleting a ConfigMap doesn't restart pods. The offline simulator had
modelled neither, which is why a live check exists at all.

On kind, the sandbox transfers and the loop does not, yet. Faults break the same service live as in the simulator
(13/14), reference fixes heal the live cluster (14/14), and the k8s-fix adapter's answers give the same verdict on
kind as offline (14/14). The full loop recovered 1 of 14 incidents. The reason was again the sandbox: Kubernetes
Events outlive the objects they describe, the namespace reset didn't clear them, and the rca adapter read the
previous scenarios' warnings as evidence. The confidence gate refused to act on most of those runs. The re-run with
events cleared is recorded in PROGRESS.md.

## What is not here

- **Large-model baseline:** gpt-oss-120b on 20 examples per task only (free-tier limits); llama-3.3-70b not run
  (Cloudflare's daily free allowance ran out). No closed frontier model.
- **CUDA (milestone 5):** no NVIDIA GPU. The llm-d CUDA overlay, the QLoRA comparison and GRPO for k8s-fix are
  ready for a CUDA box. The Mac serving numbers say nothing about GPU throughput.
- **Real Jenkins:** the checker is an offline linter. The real declarative linter is wired and not run.
- **OpenTelemetry Demo:** rca and k8s-fix use this repo's own sandbox. Config faults are real manifests that also
  break and heal on kind; app-level faults are synthetic bundles.
- **Small numbers:** test sets of 50–100 examples mean ±5–10 points of noise on most cells. The differences in the
  results table are much larger than that; the differences between the two ledger adapters are not.
