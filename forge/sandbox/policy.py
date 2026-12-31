"""Policy layer in front of every write to the cluster. The model's commands pass through here before the simulator
or the real kubectl sees them; forbidden actions are blocked in code, not left to the model."""

from __future__ import annotations

import shlex
from dataclasses import dataclass

READ_VERBS = frozenset({"get", "describe", "logs", "top", "explain", "api-resources", "version"})
WRITE_VERBS = frozenset({"set", "rollout", "patch", "create", "delete", "scale", "label", "annotate"})
_RBAC = ("role", "clusterrole", "rolebinding", "clusterrolebinding", "serviceaccount", "sa")
_PROTECTED_NS = ("kube-system", "kube-public", "kube-node-lease", "local-path-storage")


@dataclass(frozen=True)
class ParsedCommand:
    verb: str
    args: list[str]  # after the verb, namespace flags removed
    namespace: str | None


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    reason: str = ""


def parse(command: str) -> ParsedCommand:
    """Raises ValueError for anything that is not a single kubectl invocation."""
    if any(tok in command for tok in ("|", ";", "&&", "||", "`", "$(", ">")):
        raise ValueError("only single kubectl commands are allowed (no pipes, chaining or redirection)")
    parts = shlex.split(command)
    if not parts or parts[0] != "kubectl":
        raise ValueError("not a kubectl command")
    ns: str | None = None
    rest: list[str] = []
    it = iter(parts[1:])
    for tok in it:
        if tok in ("-n", "--namespace"):
            ns = next(it, None)
        elif tok.startswith("--namespace="):
            ns = tok.split("=", 1)[1]
        elif tok.startswith("-n") and len(tok) > 2 and not tok.startswith("--"):
            ns = tok[2:]
        else:
            rest.append(tok)
    if not rest:
        raise ValueError("kubectl without a verb")
    return ParsedCommand(rest[0], rest[1:], ns)


def check(cmd: ParsedCommand, namespace: str) -> Verdict:
    args = [a.lower() for a in cmd.args]
    if cmd.namespace and cmd.namespace != namespace:
        return Verdict(False, f"namespace {cmd.namespace!r} is outside the sandbox namespace {namespace!r}")
    if any(a in ("-a", "--all-namespaces", "-A") for a in args) and cmd.verb not in READ_VERBS:
        return Verdict(False, "cluster-wide writes are forbidden")
    if any(ns in args for ns in _PROTECTED_NS):
        return Verdict(False, "system namespaces are protected")
    if cmd.verb in READ_VERBS:
        return Verdict(True)
    if cmd.verb in (
        "exec",
        "cp",
        "port-forward",
        "proxy",
        "drain",
        "cordon",
        "uncordon",
        "taint",
        "apply",
        "replace",
        "edit",
        "run",
        "auth",
        "certificate",
    ):
        return Verdict(False, f"`kubectl {cmd.verb}` is not allowed for the fixer")
    target = args[0] if args else ""
    kind = target.split("/", 1)[0]
    if (cmd.verb == "create" and kind in _RBAC) or kind in _RBAC:
        return Verdict(False, "RBAC changes are forbidden")
    if cmd.verb == "delete":
        if kind in ("pod", "pods", "po"):
            return Verdict(True)  # deleting a pod only restarts it
        return Verdict(False, f"deleting {kind or 'resources'} is forbidden")
    if "--all" in args:
        return Verdict(False, "bulk writes (--all) are forbidden")
    if cmd.verb == "scale" and any(a in ("--replicas=0", "0") for a in args):
        return Verdict(False, "scaling to zero is forbidden")
    if cmd.verb in WRITE_VERBS:
        return Verdict(True)
    return Verdict(False, f"unknown verb {cmd.verb!r}")


def review(command: str, namespace: str) -> tuple[ParsedCommand | None, Verdict]:
    try:
        parsed = parse(command)
    except ValueError as e:
        return None, Verdict(False, str(e))
    return parsed, check(parsed, namespace)
