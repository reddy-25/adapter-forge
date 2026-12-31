import json
import random

from forge.data.rca.dataset import split_groups
from forge.data.rca.incidents import FAULT_TYPES, build_incident, roots_for
from forge.evals.rca_checker import score_one


def test_reference_report_scores_correct_for_every_fault():
    rng = random.Random(0)
    for fault in FAULT_TYPES:
        for root in roots_for(fault):
            inc = build_incident(fault, root, rng)
            ans = json.dumps(
                {"root_cause_service": root, "fault_type": fault, "suspects": inc.suspects, "evidence": inc.evidence}
            )
            assert inc.evidence and score_one(ans, inc.bundle, root, fault).correct, (fault, root)


def test_invented_evidence_and_wrong_root():
    inc = build_incident("bad_deploy", "payment", random.Random(1))
    invented = json.dumps(
        {"root_cause_service": "payment", "fault_type": "bad_deploy", "evidence": ["payment ERROR database is on fire"]}
    )
    r = score_one(invented, inc.bundle, "payment", "bad_deploy")
    assert r.top1 and not r.evidence_valid and not r.correct
    ranked = json.dumps(
        {
            "root_cause_service": "cart",
            "suspects": ["cart", "payment"],
            "fault_type": "bad_deploy",
            "evidence": inc.evidence,
        }
    )
    r = score_one(ranked, inc.bundle, "payment", "bad_deploy")
    assert not r.top1 and r.top3


def test_every_fault_type_is_in_training_and_test_groups_unseen():
    g = split_groups(7)
    assert {x.split(":")[0] for x in g["train"]} == set(FAULT_TYPES)
    assert not set(g["test"]) & set(g["train"])
