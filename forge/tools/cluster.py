"""Backends the Kubernetes MCP server talks to. Both take kubectl command strings, so the server, the policy
layer and the fixer's commands are the same for the simulator and for kind."""

from __future__ import annotations

import subprocess
from typing import Protocol

from forge.sandbox.kubectl import run_commands
from forge.sandbox.policy import review
from forge.sandbox.snapshot import Snapshot, from_cluster, pod_name, render
from forge.sandbox.world import NAMESPACE, Cluster


class ClusterBackend(Protocol):
    namespace: str

    def snapshot_text(self, focus: list[str] | None = None) -> str: ...
    def read(self, command: str) -> str: ...
    def write(self, command: str) -> str: ...


class SimulatedBackend:
    """Serves reads from the simulator's snapshot and applies writes to the simulated cluster."""

    def __init__(self, cluster: Cluster) -> None:
        self.cluster = cluster
        self.namespace = NAMESPACE
        self.log: list[str] = []

    def snapshot(self) -> Snapshot:
        return from_cluster(self.cluster)

    def snapshot_text(self, focus: list[str] | None = None) -> str:
        return render(self.snapshot(), focus)

    def read(self, command: str) -> str:
        parsed, verdict = review(command, self.namespace)
        if parsed is None or not verdict.allowed:
            return f"error: {verdict.reason}"
        snap = self.snapshot()
        target = parsed.args[1] if len(parsed.args) > 1 else ""
        name = target.split("/")[-1]
        if parsed.verb == "logs":
            pod = next((p for p in snap.pods if p.name == name or p.deployment == name), None)
            return "\n".join(pod.logs) if pod else f'error: pods "{name}" not found'
        if parsed.verb == "get" and parsed.args[:1] == ["pods"]:
            return render(snap, focus=[]).split("$ kubectl", 2)[1].split("\n", 1)[1]
        deps = [d for d in snap.deployments if d == name or pod_name(d) == name]
        return render(snap, focus=deps or [name])

    def write(self, command: str) -> str:
        result = run_commands(self.cluster, [command], self.namespace)[0]
        self.log.append(command)
        if result.ok:
            return "ok"
        return f"{'forbidden' if result.forbidden else 'error'}: {result.error}"


class KubectlBackend:
    """Runs reviewed commands with the real kubectl against one context (kind in the sandbox)."""

    def __init__(self, context: str, namespace: str = NAMESPACE, timeout_s: float = 30.0) -> None:
        self.context = context
        self.namespace = namespace
        self._timeout = timeout_s
        self.log: list[str] = []

    def _run(self, command: str) -> str:
        parsed, verdict = review(command, self.namespace)
        if parsed is None or not verdict.allowed:
            return f"{'forbidden' if parsed else 'error'}: {verdict.reason}"
        argv = ["kubectl", "--context", self.context, "-n", self.namespace, parsed.verb, *parsed.args]
        try:
            p = subprocess.run(argv, capture_output=True, text=True, timeout=self._timeout, check=False)
        except subprocess.TimeoutExpired:
            return "error: kubectl timed out"
        return (p.stdout + p.stderr).strip() if p.returncode == 0 else f"error: {(p.stderr or p.stdout).strip()}"

    def read(self, command: str) -> str:
        return self._run(command)

    def write(self, command: str) -> str:
        self.log.append(command)
        out = self._run(command)
        return out if out.startswith(("error", "forbidden")) else "ok"

    def snapshot_text(self, focus: list[str] | None = None) -> str:
        from forge.sandbox.live import collect_snapshot

        return render(collect_snapshot(self.context, self.namespace), focus)
