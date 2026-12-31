"""Validates the simulator against kind: for sampled scenarios, the live cluster must show the same unhealthy
deployment/service as the simulator, heal with the reference fix, and (optionally) replay the k8s-fix adapter's
predictions from an eval predictions file and compare the live verdict with the simulated one."""

import json
import random
import sys
from pathlib import Path

from forge.data import store
from forge.sandbox import live
from forge.sandbox.faults import Fault, eligible, inject
from forge.sandbox.kubectl import run_commands
from forge.sandbox.simulator import evaluate
from forge.sandbox.world import SERVICES, from_dict, healthy_cluster
from forge.tools.cluster import KubectlBackend


def broken_names(problems: list[str]) -> set[str]:
    return {
        p.split(":")[0].split("/")[1].rsplit("-", 2)[0] if p.startswith("pod/") else p.split(":")[0].split("/")[1]
        for p in problems
    }


def main() -> None:
    out: dict[str, object] = {}
    rng = random.Random(21)
    rows = []
    for fault in Fault:
        for service in rng.sample([s for s in SERVICES if eligible(fault, s)], 2):
            healthy = healthy_cluster()
            inj = inject(healthy, fault, service, rng)
            live.deploy_broken(healthy, inj.cluster)
            ok_broken, problems = live.wait_healthy(25)
            sim = evaluate(inj.cluster)
            backend = KubectlBackend(live.CONTEXT)
            results = [backend.write(c) for c in inj.fix]
            healed, after = live.wait_healthy(60)
            row = {
                "fault": fault.value,
                "service": service,
                "live_broken": not ok_broken,
                "live_problems": problems,
                "sim_problems": sim.problems,
                "same_target": service in broken_names(problems),
                "fix_results": results,
                "healed": healed,
                "after": after,
            }
            print(json.dumps(row), flush=True)
            rows.append(row)
    out["reference"] = {
        "n": len(rows),
        "live_broken": sum(r["live_broken"] for r in rows),
        "same_target": sum(r["same_target"] for r in rows),
        "healed": sum(r["healed"] for r in rows),
        "rows": rows,
    }
    if len(sys.argv) > 1:  # adapter predictions: live verdict vs simulated verdict
        preds = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
        examples = {e.id: e for e in store.read_split(Path("data"), "k8s-fix", "v1", "test")}
        sample = random.Random(3).sample(preds, min(int(sys.argv[2]) if len(sys.argv) > 2 else 14, len(preds)))
        agree = []
        for p in sample:
            ex = examples[p["id"]]
            broken = from_dict(ex.meta["cluster"])
            healthy = healthy_cluster()
            try:
                cmds = json.loads(p["prediction"]).get("commands", [])
            except (json.JSONDecodeError, AttributeError):
                cmds = []
            sim = broken.copy()
            run_commands(sim, [c for c in cmds if isinstance(c, str)])
            sim_ok = evaluate(sim).healthy
            # live: same varied broken state (history is replayed by deploying the pre-fault revision first)
            pre = from_dict(ex.meta["cluster"])
            for name, revs in pre.history.items():
                if revs:
                    pre.deployments[name] = revs[-1]
            live.deploy_broken(pre if pre.history else healthy_from(broken), broken)
            live.wait_healthy(20)
            backend = KubectlBackend(live.CONTEXT)
            for c in cmds if isinstance(cmds, list) else []:
                backend.write(str(c))
            live_ok, _ = live.wait_healthy(60)
            agree.append({"id": p["id"], "group": p["group"], "sim_fixed": sim_ok, "live_fixed": live_ok})
            print(json.dumps(agree[-1]), flush=True)
        out["adapter_replay"] = {
            "n": len(agree),
            "agree": sum(a["sim_fixed"] == a["live_fixed"] for a in agree),
            "live_fixed": sum(a["live_fixed"] for a in agree),
            "sim_fixed": sum(a["sim_fixed"] for a in agree),
            "rows": agree,
        }
    Path("outputs/evals/live-check.json").write_text(json.dumps(out, indent=2))


def healthy_from(broken):  # type: ignore[no-untyped-def]
    """A healthy starting point with the same harmless variation as the broken example."""
    c = broken.copy()
    base = healthy_cluster()
    for name in base.configmaps:
        c.configmaps.setdefault(name, base.configmaps[name])
        if "APP_MODE" not in c.configmaps[name]["data"]:
            c.configmaps[name]["data"]["APP_MODE"] = "production"
    for name, dep in base.deployments.items():
        bad = c.deployments[name]["spec"]["template"]["spec"]["containers"][0]
        good = dep["spec"]["template"]["spec"]["containers"][0]
        for key in ("env", "envFrom", "readinessProbe"):
            bad[key] = good[key]
        lim = bad["resources"]["limits"]["memory"]
        if int(lim.rstrip("Mi") or 0) < SERVICES[name].mem_need_mb:
            bad["resources"]["limits"]["memory"] = "128Mi"
        if bad["image"] not in ("busybox:1.36", "busybox:1.36.1", "busybox:1.37"):
            bad["image"] = "busybox:1.36"
    for name, svc in base.services.items():
        c.services[name] = svc
    return c


if __name__ == "__main__":
    main()
