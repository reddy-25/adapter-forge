"""End-to-end evaluation on injected faults: each scenario breaks one service, the orchestrator gets only an alert,
and the run is scored on diagnosis, recovery, wrong fixes, budget overruns and time to recovery."""

from __future__ import annotations

import random
import statistics
from dataclasses import asdict, dataclass
from typing import Any

from opentelemetry import trace

from forge.orchestrator.llm import ChatModel
from forge.orchestrator.models import Budget, Outcome, RunReport
from forge.orchestrator.pipeline import SreOrchestrator
from forge.sandbox.faults import Fault, Injected, eligible, inject
from forge.sandbox.simulator import evaluate
from forge.sandbox.world import SERVICES, healthy_cluster
from forge.tools.cluster import SimulatedBackend


@dataclass(frozen=True)
class Scenario:
    fault: Fault
    service: str
    alert: str


def scenarios(per_fault: int, seed: int = 11) -> list[Scenario]:
    rng = random.Random(seed)
    out = []
    for fault in Fault:
        services = [s for s in SERVICES if eligible(fault, s)]
        for s in rng.sample(services, min(per_fault, len(services))):
            out.append(
                Scenario(
                    fault,
                    s,
                    f"ALERT HighErrorRate frontend: 5xx ratio above 5% for 5m (calls to {s} failing)"
                    if s != "frontend"
                    else "ALERT ProbeFailure frontend: blackbox probe of the storefront failing for 3m",
                )
            )
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    rec = [r for r in rows if r["recovered"]]
    acted = [r for r in rows if r["actions"]]
    return {
        "n": n,
        "recovery_rate": len(rec) / n,
        "diagnosis_top1": sum(r["root_cause"] == r["service"] for r in rows) / n,
        "fault_accuracy": sum(r["fault_type"] == r["fault"] for r in rows) / n,
        "low_confidence_rate": sum(r["outcome"] == Outcome.LOW_CONFIDENCE for r in rows) / n,
        "wrong_fix_rate": sum(not r["recovered"] for r in acted) / n,
        "budget_exhausted_rate": sum(r["outcome"] == Outcome.BUDGET_EXHAUSTED for r in rows) / n,
        "error_rate": sum(r["outcome"] == Outcome.ERROR for r in rows) / n,
        "setup_error_rate": sum(r["outcome"] == "setup_error" for r in rows) / n,
        "mean_seconds_to_recovery": statistics.mean([r["seconds"] for r in rec]) if rec else float("nan"),
        "mean_tool_calls": statistics.mean([r["tool_calls"] for r in rows]),
        "mean_tokens": statistics.mean([r["tokens"] for r in rows]),
    }


def _row(sc: Scenario, report: RunReport) -> dict[str, Any]:
    d = asdict(report)
    d.pop("steps")
    return {"fault": sc.fault.value, "service": sc.service, **d}


def run_simulated(
    model: ChatModel, tracer: trace.Tracer, scs: list[Scenario], budget: Budget, seed: int = 5
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows = []
    for sc in scs:
        inj: Injected = inject(healthy_cluster(), sc.fault, sc.service, rng)
        backend = SimulatedBackend(inj.cluster)

        def verify(timeout_s: float, b: SimulatedBackend = backend) -> tuple[bool, list[str]]:
            h = evaluate(b.cluster)
            return h.healthy, h.problems

        rows.append(_row(sc, SreOrchestrator(model, backend, verify, tracer, budget).run(sc.alert)))
    return rows


def run_kind(
    model: ChatModel, tracer: trace.Tracer, scs: list[Scenario], budget: Budget, seed: int = 5
) -> list[dict[str, Any]]:
    from forge.sandbox import live
    from forge.tools.cluster import KubectlBackend

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for sc in scs:
        healthy = healthy_cluster()
        inj = inject(healthy, sc.fault, sc.service, rng)
        try:
            live.deploy_broken(healthy, inj.cluster)
        except live.SandboxError as e:  # one scenario that cannot be set up must not lose the others
            rows.append(
                {
                    "fault": sc.fault.value,
                    "service": sc.service,
                    "outcome": "setup_error",
                    "error": str(e),
                    "recovered": False,
                    "actions": [],
                    "root_cause": None,
                    "fault_type": None,
                }
            )
            continue
        live.wait_healthy(25)  # give the broken state time to show (back-offs, failed probes); it will not heal
        backend = KubectlBackend(live.CONTEXT)
        rows.append(_row(sc, SreOrchestrator(model, backend, live.wait_healthy, tracer, budget).run(sc.alert)))
    return rows
