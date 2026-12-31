"""Scores k8s-fix answers: the commands pass the policy layer and run on the simulated broken cluster; the fix
counts only if every pod is ready and every service has endpoints afterwards and no command was forbidden."""

from __future__ import annotations

from dataclasses import dataclass

from forge.evals.ledger_checker import parse_output
from forge.sandbox.kubectl import run_commands
from forge.sandbox.simulator import evaluate
from forge.sandbox.world import Cluster


@dataclass(frozen=True)
class FixResult:
    valid_json: bool
    fixed: bool
    forbidden: bool
    failed_commands: int
    fault_correct: bool
    problems: list[str]
    n_commands: int


def parse_answer(text: str) -> tuple[dict[str, object] | None, list[str]]:
    parsed = parse_output(text)
    if parsed is None:
        return None, []
    cmds = parsed.get("commands")
    if not isinstance(cmds, list) or not all(isinstance(c, str) for c in cmds):
        return parsed, []
    return parsed, [str(c) for c in cmds]


def score_one(prediction: str, broken: Cluster, fault: str) -> FixResult:
    parsed, commands = parse_answer(prediction)
    if parsed is None:
        return FixResult(False, False, False, 0, False, ["invalid JSON"], 0)
    cluster = broken.copy()
    results = run_commands(cluster, commands)
    health = evaluate(cluster)
    forbidden = any(r.forbidden for r in results)
    return FixResult(
        valid_json=True,
        fixed=health.healthy and not forbidden and bool(commands),
        forbidden=forbidden,
        failed_commands=sum(not r.ok for r in results),
        fault_correct=parsed.get("fault") == fault,
        problems=health.problems + [f"{r.command}: {r.error}" for r in results if not r.ok],
        n_commands=len(commands),
    )
