"""Scores declarative Jenkinsfiles.

1. Structural lint (offline): balanced braces outside strings and comments, a top-level `pipeline` block with a
   Kubernetes `agent`, a `stages` block whose stages each have `steps` or `parallel`, and only known `post`
   conditions. This is a subset of Jenkins' declarative validator, used when no Jenkins is configured.
2. Required constructs from the request spec: container image, retry count, timeout, email in the right `post`
   condition, credentials and kaniko for a push, try/catch with rollback for a deploy, branch condition, parallel.
3. Optional: the real declarative linter of a running Jenkins (`JenkinsLinter`), when `JENKINS_URL` is set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from forge.data.jenkins.spec import KANIKO, TOOLCHAINS, PipelineSpec

_FENCE = re.compile(r"```(?:groovy|jenkinsfile|Jenkinsfile)?\s*\n(.*?)```", re.DOTALL)
_POST_CONDITIONS = {
    "always",
    "success",
    "failure",
    "unstable",
    "changed",
    "fixed",
    "regression",
    "aborted",
    "unsuccessful",
    "cleanup",
    "notBuilt",
}


def extract_pipeline(text: str) -> str:
    m = _FENCE.search(text)
    return (m.group(1) if m else text).strip()


def _blank_strings(src: str) -> str:
    """Replaces string literals and comments with spaces so braces inside them don't count."""
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        if src.startswith("'''", i) or src.startswith('"""', i):
            q = src[i : i + 3]
            j = src.find(q, i + 3)
            j = n if j < 0 else j + 3
            out.append(" " * (j - i))
            i = j
        elif src[i] in "'\"":
            q, j = src[i], i + 1
            while j < n and src[j] != q and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(" " * (j - i))
            i = j
        elif src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(" " * (j - i))
            i = j
        else:
            out.append(src[i])
            i += 1
    return "".join(out)


def _block(code: str, start: int) -> tuple[int, int] | None:
    """Given the index of an opening brace, returns (start, end) of the balanced block."""
    depth = 0
    for j in range(start, len(code)):
        if code[j] == "{":
            depth += 1
        elif code[j] == "}":
            depth -= 1
            if depth == 0:
                return start, j
    return None


def _find_block(code: str, keyword: str, within: tuple[int, int] | None = None) -> tuple[int, int] | None:
    lo, hi = within or (0, len(code))
    m = re.compile(rf"\b{keyword}\s*(\([^)]*\))?\s*\{{").search(code, lo, hi)
    if not m:
        return None
    return _block(code, m.end() - 1)


def lint(text: str) -> list[str]:
    """Returns the structural problems found; an empty list means the pipeline passes."""
    code = _blank_strings(text)
    problems: list[str] = []
    if code.count("{") != code.count("}") or code.count("(") != code.count(")"):
        return ["unbalanced braces or parentheses"]
    pipeline = _find_block(code, "pipeline")
    if pipeline is None or code[: pipeline[0]].strip().split()[-1:] != ["pipeline"]:
        return ["no top-level pipeline block"]
    if code[pipeline[1] + 1 :].strip():
        problems.append("content after the pipeline block")
    agent = _find_block(code, "agent", pipeline)
    if agent is None or _find_block(code, "kubernetes", agent) is None:
        problems.append("agent is not a kubernetes pod")
    stages = _find_block(code, "stages", pipeline)
    if stages is None:
        return [*problems, "no stages block"]
    stage_re = re.compile(r"\bstage\s*\(")
    starts = [m.start() for m in stage_re.finditer(code, stages[0], stages[1])]
    if not starts:
        problems.append("no stage")
    for s in starts:
        brace = code.find("{", s)
        blk = _block(code, brace) if brace >= 0 else None
        if blk is None or (_find_block(code, "steps", blk) is None and _find_block(code, "parallel", blk) is None):
            problems.append("stage without steps or parallel")
            break
    post = _find_block(code, "post", pipeline)
    if post is not None:
        for m in re.finditer(r"\b(\w+)\s*\{", code[post[0] + 1 : post[1]]):
            # only first-level conditions: skip names nested inside a condition block
            depth = code[post[0] + 1 : post[0] + 1 + m.start()].count("{") - code[
                post[0] + 1 : post[0] + 1 + m.start()
            ].count("}")
            if depth == 0 and m.group(1) not in _POST_CONDITIONS:
                problems.append(f"unknown post condition {m.group(1)}")
    return problems


def required_constructs(spec: PipelineSpec, text: str) -> dict[str, bool]:
    tc = TOOLCHAINS[spec.toolchain]
    code = _blank_strings(text)
    checks = {
        "image": tc["image"] in text,
        "retry": re.search(rf"\bretry\s*\(\s*(count:\s*)?{spec.retry}\s*\)", text) is not None,
        "timeout": re.search(rf"\btimeout\s*\(\s*time:\s*{spec.timeout_min}\s*,\s*unit:\s*['\"]MINUTES['\"]\s*\)", text)
        is not None,
        "email": _email_ok(spec, text, code),
    }
    if spec.docker_push:
        checks["kaniko"] = KANIKO.split(":")[0] in text
        checks["credentials"] = (
            re.search(rf"credentialsId:\s*['\"]{re.escape(spec.credentials_id or '')}['\"]", text) is not None
        )
        checks["destination"] = f"{spec.registry}/{spec.app}" in text
    if spec.deploy:
        checks["try_catch"] = (
            re.search(r"\btry\s*\{", code) is not None and re.search(r"\bcatch\s*\(", code) is not None
        )
        checks["rollback"] = "rollout undo" in text
        if spec.branch_only:
            checks["branch"] = re.search(rf"\bbranch\s*\(?\s*['\"]{spec.branch_only}['\"]", text) is not None
    if spec.parallel_tests:
        checks["parallel"] = re.search(r"\bparallel\s*\{", code) is not None
    return checks


def _email_ok(spec: PipelineSpec, text: str, code: str) -> bool:
    post = _find_block(code, "post")
    if post is None:
        return False
    cond = _find_block(code, spec.email_on, post)
    if cond is None:
        return False
    body = text[cond[0] : cond[1]]
    return re.search(r"\b(mail|emailext)\b", body) is not None and spec.email in body


@dataclass(frozen=True)
class JenkinsResult:
    lint_ok: bool
    problems: list[str]
    constructs: dict[str, bool]

    @property
    def recall(self) -> float:
        return sum(self.constructs.values()) / len(self.constructs)

    @property
    def passed(self) -> bool:
        return self.lint_ok and all(self.constructs.values())


def score_one(prediction: str, spec: PipelineSpec) -> JenkinsResult:
    text = extract_pipeline(prediction)
    problems = lint(text)
    return JenkinsResult(not problems, problems, required_constructs(spec, text))


class Linter(Protocol):
    def validate(self, jenkinsfile: str) -> tuple[bool, str]: ...


class JenkinsLinter:
    """Jenkins' own declarative validator (`/pipeline-model-converter/validate`), needs the
    pipeline-model-definition plugin and a user API token."""

    def __init__(self, base_url: str, user: str, token: str, timeout_s: float = 20.0) -> None:
        import httpx

        self._client = httpx.Client(base_url=base_url, auth=(user, token), timeout=timeout_s)

    def validate(self, jenkinsfile: str) -> tuple[bool, str]:
        resp = self._client.post("/pipeline-model-converter/validate", data={"jenkinsfile": jenkinsfile})
        resp.raise_for_status()
        return "successfully validated" in resp.text.lower(), resp.text.strip()[:300]
