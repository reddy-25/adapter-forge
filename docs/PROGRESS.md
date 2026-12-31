# Progress log

A dated record per milestone: what was built, what was measured (with the setup), decisions taken while the
owner was away, and what is left. Hardware for every number: MacBook Pro M3 Pro, 18 GB unified memory, shared
with other projects' containers and jobs (heavy jobs are serialized with a machine-wide lock).

## 2026-12-31: milestones 1–4 and 6 (autonomous run)

### Decisions taken on the owner's behalf

| Decision | Why |
|---|---|
| Reference baseline is **gemma3:4b** (Ollama, Q4_K_M), not a frontier model | No frontier API key on the machine. The frontier path exists (`forge eval <task> --frontier`, any OpenAI-compatible API via `FRONTIER_*` settings) and is marked "not run (no key)" everywhere. The local `qwen3:4b` is the thinking-only 2507 build and ignores `think: false`, so it spends hundreds of tokens per answer; gemma3:4b is the strongest local model that answers directly. |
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
