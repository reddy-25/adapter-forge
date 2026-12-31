import random

from forge.data.jenkins.dataset import build, split_phrasings
from forge.data.jenkins.spec import PipelineSpec, render, sample_spec
from forge.evals.jenkins_checker import lint, score_one


def _spec(**kw):
    base = dict(
        app="orders-api",
        toolchain="maven",
        docker_push=True,
        credentials_id="registry-creds",
        deploy=True,
        retry=3,
        timeout_min=30,
        email="dev@example.com",
        email_on="failure",
        parallel_tests=True,
        branch_only="main",
    )
    return PipelineSpec(**{**base, **kw})


def test_reference_passes_every_check():
    rng = random.Random(0)
    for _ in range(50):
        spec = sample_spec(rng)
        r = score_one(render(spec), spec)
        assert r.passed, (r.problems, r.constructs)


def test_missing_constructs_detected():
    spec = _spec()
    text = render(spec)
    assert not score_one(text.replace("retry(3)", "retry(2)"), spec).constructs["retry"]
    # email under the wrong post condition does not count
    assert not score_one(text.replace("    failure {", "    success {"), spec).constructs["email"]
    assert not score_one(text.replace("rollout undo", "rollout restart"), spec).constructs["rollback"]


def test_lint_catches_structure_but_ignores_braces_in_strings():
    good = (
        "pipeline {\n agent { kubernetes { yaml '''a: {'''\n } }\n stages { stage('A') { steps { sh 'echo }' } } }\n}"
    )
    assert lint(good) == []
    assert lint(good[:-1]) == ["unbalanced braces or parentheses"]
    no_steps = "pipeline { agent { kubernetes { yaml 'x' } } stages { stage('A') { echo 'x' } } }"
    assert "stage without steps or parallel" in lint(no_steps)
    assert "agent is not a kubernetes pod" in lint(
        "pipeline { agent any\n stages { stage('A') { steps { sh 'x' } } } }"
    )


def test_fenced_answer_is_extracted():
    spec = _spec(deploy=False, branch_only=None, parallel_tests=False)
    assert score_one("Here you go:\n```groovy\n" + render(spec) + "```\nDone.", spec).passed


def test_phrasing_splits_disjoint():
    split = split_phrasings(7)
    _, splits = build(seed=7, n_train=30, n_val=5, n_test=10)
    test_groups = {e.group for e in splits["test"]}
    assert test_groups == {f"phrasing-{i}" for i in split["test"]} & test_groups
    assert not test_groups & {e.group for e in splits["train"]}
