"""Spike: does bitsandbytes 4-bit (NF4) work on MPS? Quantize a Linear layer, run forward + backward through a
LoRA-style trainable branch, and compare against the fp32 result."""

import platform
import traceback

import bitsandbytes as bnb
import torch

print("bitsandbytes", bnb.__version__, "torch", torch.__version__, platform.platform())
torch.manual_seed(0)
lin = torch.nn.Linear(256, 256, bias=False)
x = torch.randn(4, 256)
ref = lin(x)
for device in ("mps", "cpu"):
    try:
        q = bnb.nn.Linear4bit(256, 256, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4")
        q.load_state_dict(lin.state_dict())
        q = q.to(device)
        lora_a = torch.nn.Parameter(torch.zeros(256, 8, device=device, dtype=torch.bfloat16))
        xb = x.to(device, torch.bfloat16)
        lora_b = torch.ones(8, 256, device=device, dtype=torch.bfloat16)
        out = q(xb) + xb @ lora_a @ lora_b
        out.float().sum().backward()
        err = (out.float().cpu() - ref).abs().mean().item()
        print(
            f"{device}: OK weight={type(q.weight).__name__} quantized={q.weight.dtype} mean_abs_err={err:.4f} "
            f"grad={lora_a.grad is not None}"
        )
    except Exception as e:
        print(f"{device}: FAIL {type(e).__name__}: {e}")
        traceback.print_exc(limit=3)
