import json
import random

from opentelemetry.sdk.trace import TracerProvider

from forge.orchestrator.models import Budget, Outcome
from forge.orchestrator.pipeline import SreOrchestrator
from forge.sandbox.faults import Fault, inject
from forge.sandbox.simulator import evaluate
from forge.sandbox.world import healthy_cluster
from forge.tools.cluster import SimulatedBackend


class ScriptedModel:
    def __init__(self, rca, fix):
        self.answers = {"rca": rca, "k8s-fix": fix}

    def chat(self, adapter, messages, max_tokens, timeout_s):
        return self.answers[adapter](messages[-1]["content"]), 500


def _run(rca, fix, budget=None):
    inj = inject(healthy_cluster(), Fault.IMAGE_PULL, "cart", random.Random(0))
    backend = SimulatedBackend(inj.cluster)
    verify = lambda timeout: (evaluate(backend.cluster).healthy, evaluate(backend.cluster).problems)  # noqa: E731
    orch = SreOrchestrator(ScriptedModel(rca, fix), backend, verify, TracerProvider().get_tracer("t"), budget)
    return orch.run("ALERT HighErrorRate frontend"), inj, backend


def _evidence_rca(obs):
    line = next(ln for ln in obs.splitlines() if "ImagePullBackOff" in ln)
    return json.dumps({"root_cause_service": "cart", "fault_type": "image_pull", "evidence": [line]})


def test_recovers_with_correct_diagnosis_and_fix():
    fix = lambda obs: json.dumps({"commands": ["kubectl -n shop rollout undo deployment/cart"]})  # noqa: E731
    report, _, _ = _run(_evidence_rca, fix)
    assert report.outcome is Outcome.RECOVERED and report.recovered


def test_invented_evidence_stops_before_any_change():
    def rca(obs):
        return json.dumps(
            {
                "root_cause_service": "cart",
                "fault_type": "image_pull",
                "evidence": ["cart exploded"],
            }
        )

    report, _, backend = _run(rca, lambda obs: "{}")
    assert report.outcome is Outcome.LOW_CONFIDENCE and not report.actions and not backend.log


def test_failed_fix_is_rolled_back_and_escalated():
    bad = lambda obs: json.dumps({"commands": ["kubectl -n shop set env deployment/cart X=1"]})  # noqa: E731
    report, _, _ = _run(_evidence_rca, bad)
    assert report.outcome is Outcome.NOT_RECOVERED and report.rolled_back and report.escalation


def test_token_budget_stops_the_run():
    report, _, _ = _run(_evidence_rca, lambda obs: "{}", Budget(max_tokens=600))
    assert report.outcome is Outcome.BUDGET_EXHAUSTED
