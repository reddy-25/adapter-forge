from pathlib import Path

import pytest

from forge.core.errors import TrackingError
from forge.tasks.base import TaskScore
from forge.train.config import TrainConfig
from forge.train.promotion import PromotionService, decide
from forge.train.sweep import ATTENTION, trial_config


def test_trial_config_applies_params_and_never_registers():
    base = TrainConfig.model_validate(
        {"run_name": "b", "base_model": "m", "register_as": "ledger", "data": {"adapter": "ledger", "version": "v1"}}
    )
    cfg = trial_config(
        base,
        {
            "learning_rate": 1e-4,
            "r": 8,
            "alpha_multiplier": 2,
            "dropout": 0.1,
            "target_modules": "attention",
            "scheduler": "linear",
            "warmup_ratio": 0.05,
        },
        "t1",
    )
    assert (cfg.lora.r, cfg.lora.alpha, cfg.lora.target_modules) == (8, 16, ATTENTION)
    assert cfg.register_as is None and cfg.run_name == "t1" and cfg.optim.scheduler == "linear"


@pytest.mark.parametrize(
    ("cand", "champ", "promote"), [(0.8, None, True), (0.8, 0.79, True), (0.78, 0.79, False), (0.4, None, False)]
)
def test_decide(cand, champ, promote):
    assert decide(cand, champ, min_delta=0.0, floor=0.5).promote is promote


class FakeRegistry:
    def __init__(self, aliases, tags):
        self.aliases, self.tags, self.set_calls = aliases, tags, []

    def version_for_alias(self, name, alias):
        v = self.aliases.get(alias)
        return (v, f"src/{v}") if v else None

    def download(self, source, dst):
        return dst

    def version_tags(self, name, version):
        return self.tags.setdefault(version, {})

    def set_version_tags(self, name, version, tags):
        self.tags.setdefault(version, {}).update(tags)

    def set_alias(self, name, alias, version):
        self.set_calls.append((alias, version))


class FakeTask:
    name, primary_metric, max_new_tokens = "t", "acc", 8

    def load(self, *a):
        return []

    def score(self, p, e):
        return TaskScore(0, {}, [])


def test_promotion_uses_cached_champion_score_and_moves_alias():
    reg = FakeRegistry({"candidate": 3, "champion": 2}, {2: {"gate.g.acc": "0.70"}})
    scored = []

    def scorer(adapter_dir: Path, examples):
        scored.append(adapter_dir)
        return {"acc": 0.75}

    report = PromotionService(reg, FakeTask(), scorer, Path("/tmp/x")).promote("m", [], "g")
    assert report.decision.promote and reg.set_calls == [("champion", 3)]
    assert len(scored) == 1  # champion not re-evaluated
    assert reg.tags[3]["gate.g.acc"] == "0.750000"


def test_promotion_without_candidate_fails():
    with pytest.raises(TrackingError):
        PromotionService(FakeRegistry({}, {}), FakeTask(), lambda a, e: {}, Path("/tmp")).promote("m", [], "g")
