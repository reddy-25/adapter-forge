"""Router dataset: each adapter's prompts (from its own splits) plus `none` prompts that no adapter should take:
off-topic requests and near-domain questions (explain Kubernetes, install Jenkins) that the base model answers."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from forge.core.config import Settings
from forge.router.base import NONE_ADAPTER
from forge.tasks.registry import build_task

ADAPTERS = ("ledger", "promql", "jenkins-pipeline", "rca", "k8s-fix")

# (template, fillers) - split by template so test `none` prompts are phrasings never seen in training
_NONE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Give me a recipe for {x}.", ("paneer butter masala", "lemon rice", "banana bread", "dal tadka")),
    ("What's the capital of {x}?", ("Australia", "Canada", "Kenya", "Peru")),
    ("Write a short email to my manager asking for {x}.", ("a day off", "a salary review", "a new laptop")),
    ("Explain {x} to a ten year old.", ("photosynthesis", "black holes", "inflation", "the internet")),
    ("Summarize the plot of {x}.", ("Hamlet", "the Mahabharata", "Inception", "Pride and Prejudice")),
    ("Translate '{x}' into French.", ("good morning", "where is the station", "thank you very much")),
    ("What is {x} in Kubernetes, conceptually?", ("a pod", "a deployment", "an operator", "a namespace")),
    ("How do I install {x} on Ubuntu?", ("Jenkins", "Prometheus", "Docker", "kubectl")),
    ("Write a Python function that {x}.", ("reverses a string", "checks for a prime", "merges two dicts")),
    ("What are the pros and cons of {x}?", ("microservices", "remote work", "electric cars", "GraphQL")),
    ("Help me plan a {x} trip.", ("3-day Goa", "weekend Coorg", "week-long Kerala", "2-day Hampi")),
    ("Solve: {x}", ("2x + 7 = 15", "integrate x^2 dx", "what is 17% of 240", "factor x^2 - 9")),
    ("Recommend some books about {x}.", ("distributed systems", "Stoic philosophy", "Indian history")),
    ("What's the difference between {x}?", ("TCP and UDP", "a process and a thread", "RAM and ROM")),
    ("Why is my {x} slow?", ("laptop", "wifi", "phone after an update")),
    ("Tell me a joke about {x}.", ("programmers", "cats", "Mondays")),
    ("How does {x} work under the hood?", ("Prometheus scraping", "a Jenkins agent", "UPI", "DNS")),
    ("Draft a LinkedIn post about {x}.", ("my promotion", "finishing a marathon", "a new side project")),
    ("Compare {x}.", ("PostgreSQL vs MySQL", "Grafana vs Kibana", "GitLab CI vs Jenkins")),
    ("What should I learn first, {x}?", ("Go or Rust", "React or Vue", "AWS or GCP")),
)


@dataclass(frozen=True)
class RouterSample:
    text: str
    label: str
    group: str


def none_samples(seed: int = 7) -> dict[str, list[RouterSample]]:
    rng = random.Random(seed)
    idx = list(range(len(_NONE)))
    rng.shuffle(idx)
    split = {"test": idx[:5], "val": idx[5:8], "train": idx[8:]}
    out: dict[str, list[RouterSample]] = {}
    for name, ids in split.items():
        out[name] = [RouterSample(_NONE[i][0].format(x=x), NONE_ADAPTER, f"none-{i}") for i in ids for x in _NONE[i][1]]
    return out


def build(root: Path, version: str, settings: Settings, per_split: dict[str, int]) -> dict[str, list[RouterSample]]:
    """Per adapter, the first n user prompts of each split (the adapters' splits are already template-disjoint)."""
    out = none_samples()
    for adapter in ADAPTERS:
        task = build_task(adapter, settings)
        for split, n in per_split.items():
            out[split] += [
                RouterSample(e.messages[-1]["content"], adapter, e.group) for e in task.load(root, version, split)[:n]
            ]
    return out
