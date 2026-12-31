"""Builds a task by name with its dependencies (Prometheus client, Jenkins linter) from settings."""

from __future__ import annotations

from forge.core.config import Settings
from forge.core.errors import ConfigError
from forge.tasks.base import Task

TASK_NAMES = ("ledger", "promql", "jenkins-pipeline", "rca", "k8s-fix")


def build_task(name: str, settings: Settings) -> Task:
    if name == "ledger":
        from forge.tasks.ledger import LedgerTask

        return LedgerTask()
    if name == "promql":
        from forge.evals.promql_checker import HttpPromClient
        from forge.tasks.promql import PromqlTask

        return PromqlTask(HttpPromClient(settings.prometheus_url))
    if name == "jenkins-pipeline":
        from forge.evals.jenkins_checker import JenkinsLinter
        from forge.tasks.jenkins import JenkinsTask

        linter = None
        if settings.jenkins_url and settings.jenkins_user and settings.jenkins_token:
            linter = JenkinsLinter(
                settings.jenkins_url, settings.jenkins_user, settings.jenkins_token.get_secret_value()
            )
        return JenkinsTask(linter)
    if name == "rca":
        from forge.tasks.rca import RcaTask

        return RcaTask()
    if name == "k8s-fix":
        from forge.tasks.k8s_fix import K8sFixTask

        return K8sFixTask()
    raise ConfigError(f"unknown task {name!r}; known: {', '.join(TASK_NAMES)}")
