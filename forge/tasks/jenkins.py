"""`jenkins-pipeline`: request → declarative Jenkinsfile, scored by structural lint + required constructs."""

from __future__ import annotations

from pathlib import Path

from forge.data import store
from forge.data.jenkins.spec import PipelineSpec
from forge.evals.jenkins_checker import Linter, extract_pipeline, score_one
from forge.tasks.base import Example, TaskScore, check_lengths


class JenkinsTask:
    name = "jenkins-pipeline"
    primary_metric = "all_pass_rate"
    max_new_tokens = 700

    def __init__(self, linter: Linter | None = None) -> None:
        self._linter = linter

    def load(self, root: Path, version: str, split: str) -> list[Example]:
        return store.read_split(root, self.name, version, split)

    def score(self, predictions: list[str], examples: list[Example]) -> TaskScore:
        check_lengths(predictions, examples)
        rows = []
        lint_ok = recall = passed = jenkins_ok = 0.0
        for p, e in zip(predictions, examples, strict=True):
            r = score_one(p, PipelineSpec.model_validate(e.meta["spec"]))
            row: dict[str, object] = {
                "lint_ok": r.lint_ok,
                "problems": r.problems,
                "constructs": r.constructs,
                "passed": r.passed,
            }
            if self._linter is not None:
                ok, msg = self._linter.validate(extract_pipeline(p))
                row["jenkins_lint"] = ok
                row["jenkins_msg"] = msg
                jenkins_ok += ok
            rows.append(row)
            lint_ok += r.lint_ok
            recall += r.recall
            passed += r.passed
        n = len(examples)
        metrics = {"lint_pass_rate": lint_ok / n, "construct_recall": recall / n, "all_pass_rate": passed / n}
        if self._linter is not None:
            metrics["jenkins_lint_rate"] = jenkins_ok / n
        return TaskScore(n=n, metrics=metrics, rows=rows)
