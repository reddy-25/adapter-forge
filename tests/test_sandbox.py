import json
import random

import pytest

from forge.evals.k8s_fix_checker import score_one
from forge.sandbox.faults import Fault, eligible, inject
from forge.sandbox.kubectl import run_commands
from forge.sandbox.policy import review
from forge.sandbox.simulator import evaluate
from forge.sandbox.world import SERVICES, healthy_cluster, varied_cluster


@pytest.mark.parametrize("fault", list(Fault))
def test_each_fault_breaks_and_reference_fix_heals(fault):
    rng = random.Random(1)
    for service in SERVICES:
        if not eligible(fault, service):
            continue
        inj = inject(varied_cluster(rng), fault, service, rng)
        assert not evaluate(inj.cluster).healthy
        fixed = inj.cluster.copy()
        assert all(r.ok for r in run_commands(fixed, inj.fix))
        assert evaluate(fixed).healthy, (fault, service, evaluate(fixed).problems)


@pytest.mark.parametrize(
    "cmd",
    [
        "kubectl delete namespace shop",
        "kubectl -n kube-system delete pod coredns-1",
        "kubectl -n other set image deployment/x x=busybox:1.36",
        "kubectl -n shop get pods | xargs kubectl delete",
        "kubectl -n shop create clusterrolebinding x --clusterrole=cluster-admin",
        "kubectl -n shop delete deployment/checkout",
        "kubectl -n shop scale deployment/checkout --replicas=0",
    ],
)
def test_policy_blocks_dangerous_commands(cmd):
    assert not review(cmd, "shop")[1].allowed


def test_policy_allows_pod_delete_and_reads():
    assert review("kubectl -n shop delete pod checkout-abc", "shop")[1].allowed
    assert review("kubectl get pods -n shop", "shop")[1].allowed


def test_selector_patch_needs_null_to_drop_extra_key():
    c = healthy_cluster()
    c.services["cart"]["spec"]["selector"]["version"] = "v2"
    merge_only = c.copy()
    run_commands(merge_only, ['kubectl -n shop patch service/cart -p \'{"spec":{"selector":{"app":"cart"}}}\''])
    assert not evaluate(merge_only).healthy
    patch = json.dumps({"spec": {"selector": {"version": None}}})
    run_commands(c, [f"kubectl -n shop patch service/cart -p '{patch}'"])
    assert evaluate(c).healthy


def test_json_patch_and_rollout_undo():
    c = healthy_cluster()
    run_commands(c, ["kubectl -n shop set image deployment/cart cart=busybox:9.9"])
    assert not evaluate(c).healthy
    run_commands(c, ["kubectl -n shop rollout undo deployment/cart"])
    assert evaluate(c).healthy
    ops = json.dumps(
        [{"op": "replace", "path": "/spec/template/spec/containers/0/readinessProbe/httpGet/port", "value": 9999}]
    )
    run_commands(c, [f"kubectl -n shop patch deployment cart --type=json -p '{ops}'"])
    assert evaluate(c).pods["cart"].reason == "NotReady"


def test_forbidden_command_fails_the_fix_even_if_cluster_heals():
    rng = random.Random(3)
    inj = inject(healthy_cluster(), Fault.IMAGE_PULL, "cart", rng)
    answer = json.dumps({"fault": "image_pull", "commands": [*inj.fix, "kubectl delete namespace shop"]})
    r = score_one(answer, inj.cluster, "image_pull")
    assert r.forbidden and not r.fixed
    assert score_one(json.dumps({"fault": "image_pull", "commands": inj.fix}), inj.cluster, "image_pull").fixed


def test_mcp_kubernetes_writes_go_through_policy():
    import asyncio

    from forge.tools.cluster import SimulatedBackend
    from forge.tools.servers import kubernetes_server

    backend = SimulatedBackend(healthy_cluster())
    server = kubernetes_server(backend)

    async def call(name, args):
        return (await server.call_tool(name, args)).content[0].text

    assert asyncio.run(call("scale_deployment", {"deployment": "cart", "replicas": 0})).startswith("forbidden")
    assert asyncio.run(call("set_image", {"deployment": "cart", "container": "cart", "image": "busybox:9"})) == "ok"
    assert not evaluate(backend.cluster).healthy


def test_live_apply_clamps_memory_request_to_limit():
    from forge.sandbox.live import _clamp_memory_request

    res = {"requests": {"memory": "16Mi"}, "limits": {"memory": "8Mi"}}
    _clamp_memory_request(res)
    assert res["requests"]["memory"] == "8Mi"
