# llm-d manifests

Multi-LoRA serving behind the Gateway API Inference Extension (the routing layer llm-d builds on): vLLM pods hold
the base model plus every adapter's `champion`, an `InferencePool` groups them, and the endpoint picker (EPP)
routes each request to a pod by adapter affinity, queue depth and KV-cache use.

```
client ─▶ Gateway ─▶ HTTPRoute ─▶ InferencePool (adapter-forge) ─▶ EPP picks a pod ─▶ vLLM: base + LoRAs
```

- `base/`: InferencePool, EPP (Deployment, Service, RBAC) and the HTTPRoute.
- `overlays/cuda/`: real vLLM (`--enable-lora`, adapters pulled from the MLflow registry by an init container).
  Needs an NVIDIA node; not run yet (milestone 5).
- `overlays/kind-sim/`: the same topology on kind with `llm-d-inference-sim` (a CPU vLLM simulator that speaks the
  OpenAI API and the vLLM metrics the EPP reads, and accepts `--lora-modules`). Used to check that the manifests
  apply and the pods serve every adapter name. It produces no real tokens or throughput numbers.

Container ports are 8101 (vLLM / simulator) and 9002 (EPP gRPC), never 8000.

```bash
kubectl apply -f https://github.com/kubernetes-sigs/gateway-api/releases/download/v1.3.0/standard-install.yaml
kubectl apply -f https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/v1.0.0/manifests.yaml
kubectl apply -k deploy/llm-d/overlays/kind-sim
```

The Gateway itself needs an implementation with inference-extension support (kgateway, Istio or GKE); that part
is only exercised on the CUDA run.
