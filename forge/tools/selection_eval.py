"""Measures tool selection on the held-out test splits: recall@k of the reference trajectory's tools, prompt tokens
for all vs. selected tool schemas, and (with a model) whether the first tool call is a relevant tool when the
prompt holds all tools, the top-k, or only the reference tools."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from forge.tasks.base import Example
from forge.tools.selection import ToolDef, ToolSelector

FIX_TOOLS = (
    ("set image", "set_image"),
    ("rollout undo", "rollout_undo"),
    ("patch", "patch_resource"),
    ("create configmap", "create_configmap"),
    ("set env", "set_env"),
    ("set resources", "set_memory_limit"),
)
FAULT_READS = {
    "image_pull": ("get_events", "rollout_history"),
    "missing_configmap": ("get_events", "list_configmaps"),
    "missing_config_key": ("get_pod_logs", "get_configmap"),
    "missing_env": ("get_pod_logs", "get_deployment"),
    "oom_limit": ("get_events", "get_deployment"),
    "bad_probe": ("get_events", "get_deployment"),
    "bad_selector": ("get_endpoints", "get_service"),
}
OVERVIEW = "namespace_overview"


@dataclass(frozen=True)
class ToolCase:
    task: str
    query: str
    reference: frozenset[str]


def cases(task: str, examples: list[Example]) -> list[ToolCase]:
    out = []
    for e in examples:
        query = e.messages[-1]["content"]
        if task == "k8s-fix":
            cmds = json.loads(e.target)["commands"]
            fix = {tool for c in cmds for verb, tool in FIX_TOOLS if f" {verb} " in f" {c} "}
            ref = frozenset({*FAULT_READS[e.meta["fault"]], *fix})
        elif task == "rca":
            ref = frozenset({"get_pod_logs", "query", "recent_deploys"})
        elif task == "promql":
            ref = frozenset({"query"})
        elif task == "jenkins-pipeline":
            ref = frozenset({"validate_jenkinsfile"})
        else:
            continue
        out.append(ToolCase(task, query, ref))
    return out


def recall_at_k(
    selector: ToolSelector,
    tcs: list[ToolCase],
    ks: tuple[int, ...],
    per_server: int = 0,
) -> dict[str, dict[int, float]]:
    vecs = selector.embed_queries([c.query for c in tcs])
    per_task: dict[str, dict[int, list[float]]] = {}
    for c, v in zip(tcs, vecs, strict=True):
        for k in ks:
            picked = {t.name for t in selector.pick(v, k, per_server)}
            per_task.setdefault(c.task, {}).setdefault(k, []).append(len(c.reference & picked) / len(c.reference))
    return {t: {k: sum(v) / len(v) for k, v in d.items()} for t, d in per_task.items()}


def schema_tokens(tokenizer: Any, tools: list[ToolDef]) -> int:
    text = "\n".join(json.dumps(t.openai_schema()) for t in tools)
    return len(tokenizer(text).input_ids)


_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def first_call(text: str) -> str | None:
    m = _CALL.search(text)
    if not m:
        return None
    try:
        return str(json.loads(m.group(1)).get("name"))
    except json.JSONDecodeError:
        return None


SYSTEM = (
    "You are an SRE agent with tools. Start working on the request: call exactly one tool, the most useful "
    "first step. Do not answer in prose."
)


def first_tool_accuracy(
    model: Any, tokenizer: Any, device: str, tcs: list[ToolCase], tools_for: Any, max_new_tokens: int = 96
) -> tuple[float, float]:
    """Returns (relevant first-call rate, mean prompt tokens). `tools_for(case)` gives the tools in the prompt."""
    import torch

    hits, tokens = 0, 0
    for c in tcs:
        tools = tools_for(c)
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": c.query}]
        prompt = tokenizer.apply_chat_template(
            msgs,
            tools=[t.openai_schema() for t in tools],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        tokens += enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id
            )
        name = first_call(tokenizer.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=False))
        hits += name is not None and (name in c.reference or (name == OVERVIEW and c.task in ("k8s-fix", "rca")))
    return hits / len(tcs), tokens / len(tcs)


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), "utf-8")
