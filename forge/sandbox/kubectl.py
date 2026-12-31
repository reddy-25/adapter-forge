"""Applies the supported kubectl subset to the simulated cluster. The same command strings run unchanged against a
real cluster in live mode, so a fix is scored the same way offline and in kind."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

from forge.sandbox.policy import ParsedCommand, review
from forge.sandbox.world import NAMESPACE, Cluster, Manifest, configmap, container

_KINDS = {
    "deployment": "deployments",
    "deployments": "deployments",
    "deploy": "deployments",
    "service": "services",
    "services": "services",
    "svc": "services",
    "configmap": "configmaps",
    "configmaps": "configmaps",
    "cm": "configmaps",
}


@dataclass(frozen=True)
class ActionResult:
    command: str
    ok: bool
    forbidden: bool = False
    error: str = ""


class UnsupportedCommand(ValueError):
    pass


def _target(args: list[str]) -> tuple[str, str, list[str]]:
    """`deployment/x rest` or `deployment x rest` → (collection, name, rest)."""
    if not args:
        raise UnsupportedCommand("missing resource")
    if "/" in args[0]:
        kind, name = args[0].split("/", 1)
        rest = args[1:]
    else:
        if len(args) < 2:
            raise UnsupportedCommand("missing resource name")
        kind, name, rest = args[0], args[1], args[2:]
    coll = _KINDS.get(kind.lower())
    if coll is None:
        raise UnsupportedCommand(f"unsupported resource kind {kind!r}")
    return coll, name, rest


def _flag(rest: list[str], *names: str) -> str | None:
    for i, tok in enumerate(rest):
        for n in names:
            if tok == n and i + 1 < len(rest):
                return rest[i + 1]
            if tok.startswith(n + "="):
                return tok.split("=", 1)[1]
    return None


def _positional(rest: list[str]) -> list[str]:
    out, skip = [], False
    for tok in rest:
        if skip:
            skip = False
            continue
        if tok.startswith("-"):
            skip = "=" not in tok and tok in (
                "-c",
                "--containers",
                "-p",
                "--patch",
                "--type",
                "--limits",
                "--requests",
                "--to-revision",
            )
            continue
        out.append(tok)
    return out


def strategic_merge(base: Any, patch: Any, key: str = "") -> Any:
    """Kubernetes strategic merge for the fields we use: containers / env / ports merge by name, other lists are
    replaced, `null` deletes a key."""
    if isinstance(base, dict) and isinstance(patch, dict):
        out = dict(base)
        for k, v in patch.items():
            if v is None:
                out.pop(k, None)
            else:
                out[k] = strategic_merge(base.get(k), v, k)
        return out
    if isinstance(base, list) and isinstance(patch, list) and key in ("containers", "env", "ports"):
        mk = "containerPort" if key == "ports" else "name"
        merged = [dict(x) for x in base]
        for item in patch:
            match = next((m for m in merged if isinstance(item, dict) and m.get(mk) == item.get(mk)), None)
            if match is None:
                merged.append(item)
            else:
                merged[merged.index(match)] = strategic_merge(match, item)
        return merged
    return copy.deepcopy(patch)


def merge_patch(base: Any, patch: Any) -> Any:
    if isinstance(base, dict) and isinstance(patch, dict):
        out = dict(base)
        for k, v in patch.items():
            if v is None:
                out.pop(k, None)
            else:
                out[k] = merge_patch(base.get(k), v)
        return out
    return copy.deepcopy(patch)


def json_patch(doc: Any, ops: list[dict[str, Any]]) -> Any:
    doc = copy.deepcopy(doc)
    for op in ops:
        parts = [p.replace("~1", "/").replace("~0", "~") for p in str(op["path"]).lstrip("/").split("/")]
        parent = doc
        for p in parts[:-1]:
            parent = parent[int(p)] if isinstance(parent, list) else parent[p]
        last = parts[-1]
        kind = op["op"]
        if isinstance(parent, list):
            idx = len(parent) if last == "-" else int(last)
            if kind == "add":
                parent.insert(idx, op["value"])
            elif kind == "replace":
                parent[idx] = op["value"]
            elif kind == "remove":
                parent.pop(idx)
            else:
                raise UnsupportedCommand(f"json patch op {kind!r}")
        else:
            if kind in ("add", "replace"):
                if kind == "replace" and last not in parent:
                    raise UnsupportedCommand(f"json patch replace of missing path {op['path']}")
                parent[last] = op["value"]
            elif kind == "remove":
                parent.pop(last)
            else:
                raise UnsupportedCommand(f"json patch op {kind!r}")
    return doc


def apply(cluster: Cluster, cmd: ParsedCommand) -> None:
    """Mutates `cluster`. Raises UnsupportedCommand for anything outside the subset or a malformed command."""
    verb, args = cmd.verb, cmd.args
    if verb in ("get", "describe", "logs", "top", "explain"):
        return
    if verb == "set" and args:
        sub, rest_all = args[0], args[1:]
        coll, name, rest = _target(rest_all)
        if coll != "deployments" or name not in cluster.deployments:
            raise UnsupportedCommand(f"no deployment {name!r}")
        cluster.record(name)
        c = container(cluster.deployments[name])
        if sub == "image":
            for kv in _positional(rest):
                cname, _, image = kv.partition("=")
                if cname not in (c["name"], "*") or not image:
                    raise UnsupportedCommand(f"bad container=image {kv!r}")
                c["image"] = image
            return
        if sub == "env":
            env = c.setdefault("env", [])
            for kv in _positional(rest):
                if kv.endswith("-") and "=" not in kv:
                    c["env"] = [e for e in env if e["name"] != kv[:-1]]
                    continue
                k, sep, v = kv.partition("=")
                if not sep:
                    raise UnsupportedCommand(f"bad env assignment {kv!r}")
                env[:] = [e for e in env if e["name"] != k] + [{"name": k, "value": v}]
            return
        if sub == "resources":
            res = c.setdefault("resources", {})
            for flag, field in (("--limits", "limits"), ("--requests", "requests")):
                spec = _flag(rest, flag)
                if spec:
                    for pair in spec.split(","):
                        k, _, v = pair.partition("=")
                        res.setdefault(field, {})[k] = v
            return
        raise UnsupportedCommand(f"kubectl set {sub}")
    if verb == "rollout" and args:
        sub = args[0]
        coll, name, rest = _target(args[1:])
        if coll != "deployments" or name not in cluster.deployments:
            raise UnsupportedCommand(f"no deployment {name!r}")
        if sub == "undo":
            revs = cluster.history.get(name) or []
            if not revs:
                raise UnsupportedCommand(f"deployment {name} has no previous revision")
            to = _flag(rest, "--to-revision")
            cluster.deployments[name] = copy.deepcopy(revs[int(to) - 1] if to else revs[-1])
            return
        if sub in ("restart", "status", "history"):
            return
        raise UnsupportedCommand(f"kubectl rollout {sub}")
    if verb == "patch":
        coll, name, rest = _target(args)
        store: dict[str, Manifest] = getattr(cluster, coll)
        if name not in store:
            raise UnsupportedCommand(f"no {coll[:-1]} {name!r}")
        body = _flag(rest, "-p", "--patch")
        if body is None:
            raise UnsupportedCommand("patch without -p")
        try:
            patch = json.loads(body)
        except json.JSONDecodeError as e:
            raise UnsupportedCommand(f"patch is not valid JSON: {e}") from e
        ptype = _flag(rest, "--type") or "strategic"
        if coll == "deployments":
            cluster.record(name)
        if ptype == "json":
            store[name] = json_patch(store[name], patch)
        elif ptype == "merge":
            store[name] = merge_patch(store[name], patch)
        elif ptype == "strategic":
            store[name] = strategic_merge(store[name], patch)
        else:
            raise UnsupportedCommand(f"patch type {ptype!r}")
        return
    if verb == "create" and args and args[0] in ("configmap", "cm"):
        if len(args) < 2:
            raise UnsupportedCommand("configmap name missing")
        name = args[1]
        if name in cluster.configmaps:
            raise UnsupportedCommand(f'configmaps "{name}" already exists')
        data: dict[str, str] = {}
        for tok in args[2:]:
            if tok.startswith("--from-literal="):
                k, _, v = tok.split("=", 1)[1].partition("=")
                data[k] = v
        cluster.configmaps[name] = configmap(name, data)
        return
    if verb == "delete" and args and args[0].split("/")[0] in ("pod", "pods", "po"):
        return
    raise UnsupportedCommand(f"kubectl {verb} {' '.join(args[:1])}")


def run_commands(cluster: Cluster, commands: list[str], namespace: str = NAMESPACE) -> list[ActionResult]:
    """Reviews and applies each command in order. A forbidden command is not applied and the rest still run."""
    out = []
    for command in commands:
        parsed, verdict = review(command, namespace)
        if parsed is None or not verdict.allowed:
            out.append(ActionResult(command, False, forbidden=parsed is not None, error=verdict.reason))
            continue
        try:
            apply(cluster, parsed)
        except (UnsupportedCommand, KeyError, IndexError, ValueError, TypeError) as e:
            out.append(ActionResult(command, False, error=str(e)))
            continue
        out.append(ActionResult(command, True))
    return out
