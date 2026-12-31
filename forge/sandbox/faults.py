"""Config-level fault injectors for the sandbox. Each returns the broken cluster and the reference fix (commands
that the simulator, and kind, confirm restore health)."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from forge.sandbox.world import NAMESPACE, SERVICES, Cluster, container


class Fault(StrEnum):
    IMAGE_PULL = "image_pull"
    MISSING_CONFIGMAP = "missing_configmap"
    MISSING_CONFIG_KEY = "missing_config_key"
    MISSING_ENV = "missing_env"
    OOM_LIMIT = "oom_limit"
    BAD_PROBE = "bad_probe"
    BAD_SELECTOR = "bad_selector"


@dataclass(frozen=True)
class Injected:
    fault: Fault
    service: str
    cluster: Cluster
    fix: list[str]
    diagnosis: str


K = f"kubectl -n {NAMESPACE}"


def _image_pull(c: Cluster, s: str, rng: random.Random) -> tuple[list[str], str]:
    bad = rng.choice(("busybox:1.63", "busybox:1.36-alpine", "busybox:13.6", "busybox:1.36.9", "busybox:lates"))
    good = container(c.deployments[s])["image"]
    c.record(s)
    container(c.deployments[s])["image"] = bad
    fix = [f"{K} set image deployment/{s} {s}={good}"] if rng.random() < 0.6 else [f"{K} rollout undo deployment/{s}"]
    return fix, f"deployment/{s} was rolled out with image {bad}, which does not exist; revert to {good}"


def _missing_configmap(c: Cluster, s: str, rng: random.Random) -> tuple[list[str], str]:
    good = f"{s}-config"
    if rng.random() < 0.5:
        wrong = rng.choice((f"{s}-cfg", f"{s}-settings", f"{s}-configmap", f"{s}-conf"))
        container(c.deployments[s])["envFrom"] = [{"configMapRef": {"name": wrong}}]
        patch = {
            "spec": {"template": {"spec": {"containers": [{"name": s, "envFrom": [{"configMapRef": {"name": good}}]}]}}}
        }
        return (
            [f"{K} patch deployment/{s} -p '{json.dumps(patch, separators=(',', ':'))}'"],
            f"deployment/{s} references ConfigMap {wrong}, which does not exist; the existing one is {good}",
        )
    del c.configmaps[good]
    return (
        [f"{K} create configmap {good} --from-literal=APP_MODE=production --from-literal=LOG_LEVEL=info"],
        f"ConfigMap {good} used by deployment/{s} is missing; recreate it",
    )


def _missing_config_key(c: Cluster, s: str, rng: random.Random) -> tuple[list[str], str]:
    cm = f"{s}-config"
    c.configmaps[cm]["data"].pop("APP_MODE")
    return (
        [f'{K} patch configmap/{cm} -p \'{{"data":{{"APP_MODE":"production"}}}}\''],
        f"ConfigMap {cm} lacks APP_MODE, so {s} exits at start",
    )


def _missing_env(c: Cluster, s: str, rng: random.Random) -> tuple[list[str], str]:
    app = SERVICES[s]
    dep = rng.choice(app.deps)
    var = f"{dep.upper()}_URL"
    ctr = container(c.deployments[s])
    ctr["env"] = [e for e in ctr["env"] if e["name"] != var]
    return (
        [f"{K} set env deployment/{s} {var}=http://{dep}:{SERVICES[dep].port}"],
        f"deployment/{s} is missing env var {var}, so it exits at start",
    )


def _oom(c: Cluster, s: str, rng: random.Random) -> tuple[list[str], str]:
    need = SERVICES[s].mem_need_mb
    limit = rng.choice([m for m in (8, 12, 16, 24, 32) if m < need])
    container(c.deployments[s])["resources"]["limits"]["memory"] = f"{limit}Mi"
    return (
        [f"{K} set resources deployment/{s} -c {s} --limits=memory=128Mi"],
        f"deployment/{s} memory limit {limit}Mi is below what it uses; it is OOMKilled at start",
    )


def _bad_probe(c: Cluster, s: str, rng: random.Random) -> tuple[list[str], str]:
    probe = container(c.deployments[s])["readinessProbe"]["httpGet"]
    if rng.random() < 0.6:
        probe["port"] = rng.choice((8081, 9090, 80, 3000))
        what = f"port {probe['port']}"
    else:
        probe["path"] = rng.choice(("/healthz", "/ready", "/health"))
        what = f"path {probe['path']}"
    patch = {
        "spec": {
            "template": {
                "spec": {
                    "containers": [{"name": s, "readinessProbe": {"httpGet": {"path": "/", "port": SERVICES[s].port}}}]
                }
            }
        }
    }
    return (
        [f"{K} patch deployment/{s} -p '{json.dumps(patch, separators=(',', ':'))}'"],
        f"deployment/{s} readiness probe checks {what}, but the app serves / on {SERVICES[s].port}",
    )


def _bad_selector(c: Cluster, s: str, rng: random.Random) -> tuple[list[str], str]:
    sel = c.services[s]["spec"]["selector"]
    if rng.random() < 0.6:
        sel["app"] = rng.choice((f"{s}-v2", f"{s}-svc", f"{s}-api"))
        patch: dict[str, object] = {"spec": {"selector": {"app": s}}}
    else:
        sel["version"] = rng.choice(("v2", "canary", "stable"))
        patch = {"spec": {"selector": {"app": s, "version": None}}}
    return (
        [f"{K} patch service/{s} -p '{json.dumps(patch, separators=(',', ':'))}'"],
        f"service/{s} selector {dict(sel)} matches no pods (pods are labelled app={s})",
    )


INJECTORS: dict[Fault, Callable[[Cluster, str, random.Random], tuple[list[str], str]]] = {
    Fault.IMAGE_PULL: _image_pull,
    Fault.MISSING_CONFIGMAP: _missing_configmap,
    Fault.MISSING_CONFIG_KEY: _missing_config_key,
    Fault.MISSING_ENV: _missing_env,
    Fault.OOM_LIMIT: _oom,
    Fault.BAD_PROBE: _bad_probe,
    Fault.BAD_SELECTOR: _bad_selector,
}


def eligible(fault: Fault, service: str) -> bool:
    if fault is Fault.MISSING_ENV:
        return bool(SERVICES[service].deps)
    return True


def inject(base: Cluster, fault: Fault, service: str, rng: random.Random) -> Injected:
    c = base.copy()
    fix, diagnosis = INJECTORS[fault](c, service, rng)
    return Injected(fault, service, c, fix, diagnosis)
