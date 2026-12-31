"""The shop app as real Kubernetes manifests plus the hidden facts the simulator needs.

Every workload is busybox `httpd`, so the same manifests run in kind with one 4 MB image. A container checks its
own requirements at start (required env vars, memory it allocates) and fails the way a real app would.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

NAMESPACE = "shop"
IMAGE = "busybox:1.36"
AVAILABLE_IMAGES = frozenset({"busybox:1.36", "busybox:1.36.1", "busybox:1.37"})

Manifest = dict[str, Any]


@dataclass(frozen=True)
class AppSpec:
    """What one service needs to be healthy. Hidden from the model; it sees only manifests, status and logs."""

    name: str
    port: int
    deps: tuple[str, ...] = ()  # services it calls; each needs a <DEP>_URL env var
    config_keys: tuple[str, ...] = ("APP_MODE",)  # keys it reads from its ConfigMap through envFrom
    alloc_mb: int = 8  # memory the process holds at start

    @property
    def required_env(self) -> tuple[str, ...]:
        return tuple(f"{d.upper()}_URL" for d in self.deps)

    @property
    def mem_need_mb(self) -> int:
        return self.alloc_mb + 8


SERVICES: dict[str, AppSpec] = {
    "frontend": AppSpec("frontend", 8080, deps=("checkout", "catalog")),
    "checkout": AppSpec("checkout", 8080, deps=("payment", "cart"), alloc_mb=24),
    "payment": AppSpec("payment", 8080, alloc_mb=16),
    "cart": AppSpec("cart", 8080, alloc_mb=12),
    "catalog": AppSpec("catalog", 8080, alloc_mb=40),
}


def startup_script(app: AppSpec) -> str:
    checks = [
        f'test -n "${k}" || {{ echo "FATAL: {k} is not set"; exit 1; }}' for k in (*app.config_keys, *app.required_env)
    ]
    alloc = f"dd if=/dev/zero of=/dev/shm/heap bs=1M count={app.alloc_mb} 2>/dev/null"
    serve = f"mkdir -p /www && echo ok > /www/index.html && httpd -f -p {app.port} -h /www"
    return "; ".join([*checks, alloc, f'echo "{app.name} listening on :{app.port}"', serve])


def deployment(app: AppSpec, mem_limit: str = "128Mi") -> Manifest:
    env = [{"name": f"{d.upper()}_URL", "value": f"http://{d}:{SERVICES[d].port}"} for d in app.deps]
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": app.name, "namespace": NAMESPACE, "labels": {"app": app.name}},
        "spec": {
            "replicas": 1,
            # Recreate: a broken rollout replaces the pod instead of leaving the old one serving, so the symptom is
            # visible (and matches the simulator, which models one pod per deployment)
            "strategy": {"type": "Recreate"},
            "selector": {"matchLabels": {"app": app.name}},
            "template": {
                "metadata": {"labels": {"app": app.name}},
                "spec": {
                    "containers": [
                        {
                            "name": app.name,
                            "image": IMAGE,
                            "command": ["sh", "-c", startup_script(app)],
                            "ports": [{"containerPort": app.port}],
                            "env": env,
                            "envFrom": [{"configMapRef": {"name": f"{app.name}-config"}}],
                            "resources": {
                                "requests": {"memory": "16Mi", "cpu": "10m"},
                                "limits": {"memory": mem_limit},
                            },
                            "readinessProbe": {
                                "httpGet": {"path": "/", "port": app.port},
                                "periodSeconds": 2,
                                "failureThreshold": 2,
                            },
                        }
                    ]
                },
            },
        },
    }


def service(app: AppSpec) -> Manifest:
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": app.name, "namespace": NAMESPACE},
        "spec": {"selector": {"app": app.name}, "ports": [{"port": app.port, "targetPort": app.port}]},
    }


def configmap(name: str, data: dict[str, str]) -> Manifest:
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": name, "namespace": NAMESPACE},
        "data": dict(data),
    }


@dataclass
class Cluster:
    """Desired state of the namespace: what `kubectl apply` would hold. The simulator derives pod status from it."""

    deployments: dict[str, Manifest] = field(default_factory=dict)
    services: dict[str, Manifest] = field(default_factory=dict)
    configmaps: dict[str, Manifest] = field(default_factory=dict)
    history: dict[str, list[Manifest]] = field(default_factory=dict)  # previous deployment revisions

    def copy(self) -> Cluster:
        return copy.deepcopy(self)

    def manifests(self) -> list[Manifest]:
        return [*self.configmaps.values(), *self.deployments.values(), *self.services.values()]

    def record(self, name: str) -> None:
        """Saves the current deployment as a revision before a change, like a rollout."""
        self.history.setdefault(name, []).append(copy.deepcopy(self.deployments[name]))


def healthy_cluster(services: tuple[str, ...] | None = None) -> Cluster:
    c = Cluster()
    for name in services or tuple(SERVICES):
        app = SERVICES[name]
        c.configmaps[f"{name}-config"] = configmap(f"{name}-config", {"APP_MODE": "production", "LOG_LEVEL": "info"})
        c.deployments[name] = deployment(app)
        c.services[name] = service(app)
    return c


def varied_cluster(rng: Any) -> Cluster:
    """A healthy cluster with harmless variation (limits, log levels, image patch versions), so the broken field is
    not the only thing that differs between examples."""
    c = healthy_cluster()
    for name, dep in c.deployments.items():
        ctr = container(dep)
        ctr["resources"]["limits"]["memory"] = rng.choice(("64Mi", "96Mi", "128Mi", "256Mi"))
        if SERVICES[name].mem_need_mb > 64 and ctr["resources"]["limits"]["memory"] == "64Mi":
            ctr["resources"]["limits"]["memory"] = "128Mi"
        ctr["image"] = rng.choice(sorted(AVAILABLE_IMAGES))
        c.configmaps[f"{name}-config"]["data"]["LOG_LEVEL"] = rng.choice(("info", "debug", "warn"))
    return c


def to_dict(c: Cluster) -> dict[str, Any]:
    return {"deployments": c.deployments, "services": c.services, "configmaps": c.configmaps, "history": c.history}


def from_dict(d: dict[str, Any]) -> Cluster:
    return Cluster(
        copy.deepcopy(d["deployments"]),
        copy.deepcopy(d["services"]),
        copy.deepcopy(d["configmaps"]),
        copy.deepcopy(d.get("history") or {}),
    )


def container(dep: Manifest) -> dict[str, Any]:
    first: dict[str, Any] = dep["spec"]["template"]["spec"]["containers"][0]
    return first
