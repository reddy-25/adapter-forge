"""diagnose → fix → verify, with budgets, timeouts and explicit failure handling. Every run ends in a RunReport."""

from __future__ import annotations

import time
from collections.abc import Callable

from opentelemetry import trace

from forge.core.errors import ForgeError
from forge.core.logging import get_logger
from forge.data.k8s_fix.dataset import prompt_messages as fix_prompt
from forge.data.rca.dataset import prompt_messages as rca_prompt
from forge.data.rca.incidents import CONFIG_FAULTS
from forge.evals.k8s_fix_checker import parse_answer
from forge.evals.ledger_checker import parse_output
from forge.orchestrator.llm import ChatModel
from forge.orchestrator.models import Budget, Outcome, RunReport, Step
from forge.sandbox.world import SERVICES
from forge.tools.cluster import ClusterBackend

log = get_logger(__name__)

Verifier = Callable[[float], tuple[bool, list[str]]]  # timeout → (healthy, problems)


class BudgetExceeded(ForgeError):
    pass


class SreOrchestrator:
    def __init__(
        self,
        model: ChatModel,
        backend: ClusterBackend,
        verify: Verifier,
        tracer: trace.Tracer,
        budget: Budget | None = None,
        rca_adapter: str = "rca",
        fix_adapter: str = "k8s-fix",
    ) -> None:
        self._model = model
        self._backend = backend
        self._verify = verify
        self._tracer = tracer
        self._budget = budget or Budget()
        self._rca = rca_adapter
        self._fix = fix_adapter

    def run(self, alert: str) -> RunReport:
        report = RunReport(Outcome.ERROR, alert)
        started = time.monotonic()
        with self._tracer.start_as_current_span("sre.request") as root:
            root.set_attribute("sre.alert", alert)
            try:
                self._pipeline(report, started)
            except BudgetExceeded as e:
                report.outcome = Outcome.BUDGET_EXHAUSTED
                report.escalation = str(e)
            except ForgeError as e:
                report.outcome = Outcome.ERROR
                report.escalation = f"{type(e).__name__}: {e}"
            report.seconds = time.monotonic() - started
            root.set_attributes(
                {
                    "sre.outcome": report.outcome.value,
                    "sre.tool_calls": report.tool_calls,
                    "sre.tokens": report.tokens,
                    "sre.recovered": report.recovered,
                }
            )
        log.info(
            "sre_run",
            outcome=report.outcome.value,
            root=report.root_cause,
            fault=report.fault_type,
            actions=len(report.actions),
            seconds=round(report.seconds, 1),
        )
        return report

    # -- steps -------------------------------------------------------------------------------------------------

    def _check(self, report: RunReport, started: float) -> None:
        b = self._budget
        if report.tool_calls > b.max_tool_calls:
            raise BudgetExceeded(f"tool-call budget exhausted ({report.tool_calls} > {b.max_tool_calls})")
        if report.tokens > b.max_tokens:
            raise BudgetExceeded(f"token budget exhausted ({report.tokens} > {b.max_tokens})")
        if time.monotonic() - started > b.max_seconds:
            raise BudgetExceeded(f"time budget exhausted ({b.max_seconds:.0f}s)")

    def _call(
        self, report: RunReport, adapter: str, messages: list[dict[str, str]], max_tokens: int, started: float
    ) -> str:
        with self._tracer.start_as_current_span("model.call") as span:
            t0 = time.monotonic()
            text, tokens = self._model.chat(adapter, messages, max_tokens, self._budget.model_timeout_s)
            report.tokens += tokens
            span.set_attributes(
                {
                    "gen_ai.request.model": adapter,
                    "gen_ai.usage.total_tokens": tokens,
                    "latency_s": time.monotonic() - t0,
                }
            )
        self._check(report, started)
        return text

    def _read(self, report: RunReport, started: float) -> str:
        with self._tracer.start_as_current_span("tool.call") as span:
            span.set_attributes({"tool.server": "kubernetes", "tool.name": "namespace_overview"})
            report.tool_calls += 1
            self._check(report, started)
            for attempt in range(2):  # reads are idempotent: one retry
                try:
                    text = self._backend.snapshot_text()
                    span.set_attribute("tool.result_chars", len(text))
                    return text
                except ForgeError:
                    if attempt:
                        raise
        raise AssertionError("unreachable")

    def _pipeline(self, report: RunReport, started: float) -> None:
        # 1. diagnose
        t0 = time.monotonic()
        with self._tracer.start_as_current_span("step.diagnose") as span:
            observation = self._read(report, started)
            bundle = f"{report.alert}\n== CLUSTER ==\n{observation}"
            parsed = parse_output(self._call(report, self._rca, rca_prompt(bundle), 320, started)) or {}
            report.root_cause = str(parsed.get("root_cause_service") or "") or None
            report.fault_type = str(parsed.get("fault_type") or "") or None
            ev = parsed.get("evidence")
            report.evidence = [str(e) for e in ev] if isinstance(ev, list) else []
            report.summary = str(parsed.get("summary") or "")
            confident, why = self._confidence(report, bundle)
            span.set_attributes(
                {
                    "sre.root_cause": report.root_cause or "",
                    "sre.fault": report.fault_type or "",
                    "sre.confident": confident,
                }
            )
        report.steps.append(Step("diagnose", time.monotonic() - t0, {"confident": confident, "why": why}))
        if not confident:
            report.outcome = Outcome.LOW_CONFIDENCE
            report.escalation = f"diagnosis not trusted ({why}); no change made"
            return

        # 2. fix
        t0 = time.monotonic()
        with self._tracer.start_as_current_span("step.fix") as span:
            _, commands = parse_answer(self._call(report, self._fix, fix_prompt(observation), 256, started))
            commands = commands[: self._budget.max_commands]
            if not commands:
                report.outcome = Outcome.NO_FIX
                report.escalation = "the fixer proposed no usable command"
                return
            for cmd in commands:
                report.tool_calls += 1
                self._check(report, started)
                with self._tracer.start_as_current_span("tool.call") as tspan:
                    result = self._backend.write(cmd)
                    tspan.set_attributes(
                        {
                            "tool.server": "kubernetes",
                            "tool.name": "kubectl",
                            "tool.args_hash": hash(cmd) & 0xFFFFFFFF,
                            "tool.result": result[:80],
                        }
                    )
                report.actions.append(cmd)
                report.action_results.append(result)
            span.set_attribute("sre.actions", len(commands))
        report.steps.append(Step("fix", time.monotonic() - t0, {"commands": len(commands)}))

        # 3. verify
        t0 = time.monotonic()
        with self._tracer.start_as_current_span("step.verify") as span:
            report.tool_calls += 1
            remaining = self._budget.max_seconds - (time.monotonic() - started)
            healthy, problems = self._verify(max(1.0, min(self._budget.verify_timeout_s, remaining)))
            span.set_attributes({"sre.healthy": healthy})
        report.steps.append(Step("verify", time.monotonic() - t0, {"healthy": healthy, "problems": problems[:5]}))
        report.recovered = healthy
        if healthy:
            report.outcome = Outcome.RECOVERED
            return
        report.outcome = Outcome.NOT_RECOVERED
        self._rollback(report)
        report.escalation = f"still unhealthy after the fix: {'; '.join(problems[:3])}"

    def _confidence(self, report: RunReport, bundle: str) -> tuple[bool, str]:
        """Rule-based gate: a known service, a fault the fixer handles, and evidence quoted from the bundle."""
        if report.root_cause not in SERVICES:
            return False, f"root cause {report.root_cause!r} is not a sandbox service"
        if report.fault_type not in CONFIG_FAULTS:
            return False, f"fault {report.fault_type!r} is not a config fault the fixer can repair"
        lines = {" ".join(ln.split()) for ln in bundle.splitlines()}
        if not report.evidence or not all(" ".join(e.split()) in lines for e in report.evidence):
            return False, "evidence is missing or not quoted from the observation"
        return True, "ok"

    def _rollback(self, report: RunReport) -> None:
        """Deployment changes are reversible with `rollout undo`; ConfigMap and Service edits are reported for a
        human instead of being guessed back."""
        changed = []
        for cmd, result in zip(report.actions, report.action_results, strict=True):
            if result != "ok":
                continue
            for token in cmd.split():
                if token.startswith(("deployment/", "deploy/")) and token not in changed:
                    changed.append(token)
        for dep in reversed(changed):
            ns = self._backend.namespace
            out = self._backend.write(f"kubectl -n {ns} rollout undo {dep}")
            report.tool_calls += 1
            report.rolled_back.append(f"{dep}: {out}")
