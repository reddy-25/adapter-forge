# Adapter Forge

One small open model, several LoRA adapters fine-tuned for real engineering tasks (Kubernetes fixes, RCA, Jenkins
pipelines, PromQL, bank SMS parsing), a router that picks the adapter, and multi-LoRA serving with vLLM and llm-d.
Each adapter is scored by an automatic check against the base model and a prompted frontier model.

Status: design. See [docs/DESIGN.md](docs/DESIGN.md). Results appear here only once measured.
