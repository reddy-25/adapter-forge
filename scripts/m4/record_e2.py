"""Appends the batch E2 (kind) results to docs/PROGRESS.md: simulator-vs-kind check and the orchestrator on kind."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path


def load(p: str) -> dict | None:  # type: ignore[type-arg]
    f = Path(p)
    return json.loads(f.read_text()) if f.exists() else None


SRE_ONLY = "--sre-only" in sys.argv  # batch E3: orchestrator re-run after clearing stale events
title = "batch E3, stale events cleared" if SRE_ONLY else "batch E2"
lines = [f"\n**kind (live) results, {title}** (recorded automatically {datetime.now(UTC):%Y-%m-%d %H:%M} UTC):\n"]
lc = None if SRE_ONLY else load("outputs/evals/live-check.json")
if lc:
    r = lc["reference"]
    lines.append(
        f"- Simulator vs kind, reference fixes: {r['n']} scenarios (7 faults × 2 services); broken on kind "
        f"{r['live_broken']}/{r['n']}, same broken service as the simulator {r['same_target']}/{r['n']}, healed by "
        f"the reference fix {r['healed']}/{r['n']}."
    )
    a = lc.get("adapter_replay")
    if a:
        lines.append(
            f"- k8s-fix adapter predictions replayed on kind: {a['n']} examples; fixed on kind {a['live_fixed']}, "
            f"in the simulator {a['sim_fixed']}; verdicts agree {a['agree']}/{a['n']}."
        )
suffix = "-e3" if SRE_ONLY else ""
for name, label in (
    (f"sre-eval-kind{suffix}", "free-form"),
    (f"sre-eval-kind{suffix}-structured", "constrained decoding"),
):
    d = load(f"outputs/evals/{name}.json")
    if d:
        s = d["summary"]
        lines.append(
            f"- Orchestrator on kind, {label}: n={s['n']}, recovered {s['recovery_rate']:.2f}, root cause top-1 "
            f"{s['diagnosis_top1']:.2f}, low confidence {s['low_confidence_rate']:.2f}, wrong fix "
            f"{s['wrong_fix_rate']:.2f}, setup errors {s.get('setup_error_rate', 0):.2f}, mean time to recovery "
            f"{s['mean_seconds_to_recovery']:.1f} s."
        )
        Path("evals/results").mkdir(parents=True, exist_ok=True)
        Path(f"evals/results/{name}.json").write_text(json.dumps(d, indent=2))
if lc:
    Path("evals/results/live-check.json").write_text(json.dumps(lc, indent=2))
epp = Path("outputs/logs/epp.log")
if epp.exists() and not SRE_ONLY:
    ok = "failed to create scheduler" not in epp.read_text()
    lines.append(f"- llm-d on kind: EPP {'started with the scheduler config' if ok else 'still failed, see logs'}.")
with Path("docs/PROGRESS.md").open("a") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
