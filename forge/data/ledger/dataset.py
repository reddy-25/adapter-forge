"""Build, write and read versioned ledger datasets (JSONL + manifest)."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from forge.core.errors import DatasetError
from forge.data.ledger.generator import LedgerSmsGenerator
from forge.data.ledger.schema import LedgerSample
from forge.data.ledger.split import split_templates
from forge.data.ledger.templates import TEMPLATES, Template

SPLITS = ("train", "val", "test")


class DatasetSpec(BaseModel):
    version: str
    seed: int = 7
    n_train: int = 2000
    n_val: int = 200
    n_test: int = 300


class Manifest(BaseModel):
    spec: DatasetSpec
    templates: dict[str, list[str]]
    counts: dict[str, int]
    sha256: dict[str, str]


@dataclass(frozen=True)
class LedgerDataset:
    manifest: Manifest
    splits: dict[str, list[LedgerSample]]


def build(spec: DatasetSpec, templates: tuple[Template, ...] = TEMPLATES) -> LedgerDataset:
    split = split_templates(templates, seed=spec.seed)
    gen = LedgerSmsGenerator(seed=spec.seed)
    pick = random.Random(spec.seed + 1)
    pools = {"train": split.train, "val": split.val, "test": split.test}
    sizes = {"train": spec.n_train, "val": spec.n_val, "test": spec.n_test}
    out: dict[str, list[LedgerSample]] = {}
    for name in SPLITS:
        pool = pools[name]
        out[name] = [gen.sample(pick.choice(pool), f"{name}-{i:05d}") for i in range(sizes[name])]
    manifest = Manifest(
        spec=spec,
        templates={k: sorted(t.id for t in v) for k, v in pools.items()},
        counts={k: len(v) for k, v in out.items()},
        sha256={k: _digest(v) for k, v in out.items()},
    )
    return LedgerDataset(manifest=manifest, splits=out)


def write(dataset: LedgerDataset, root: Path) -> Path:
    target = root / "ledger" / dataset.manifest.spec.version
    target.mkdir(parents=True, exist_ok=True)
    for name, samples in dataset.splits.items():
        (target / f"{name}.jsonl").write_text("".join(s.model_dump_json() + "\n" for s in samples), "utf-8")
    (target / "manifest.json").write_text(dataset.manifest.model_dump_json(indent=2), "utf-8")
    return target


def read(root: Path, version: str) -> LedgerDataset:
    target = root / "ledger" / version
    manifest_path = target / "manifest.json"
    if not manifest_path.exists():
        raise DatasetError(f"dataset ledger/{version} not found under {root}; run `forge data ledger`")
    manifest = Manifest.model_validate_json(manifest_path.read_text("utf-8"))
    splits: dict[str, list[LedgerSample]] = {}
    for name in SPLITS:
        lines = (target / f"{name}.jsonl").read_text("utf-8").splitlines()
        splits[name] = [LedgerSample.model_validate(json.loads(line)) for line in lines if line]
        if _digest(splits[name]) != manifest.sha256[name]:
            raise DatasetError(f"ledger/{version}/{name}.jsonl does not match its manifest hash")
    return LedgerDataset(manifest=manifest, splits=splits)


def _digest(samples: list[LedgerSample]) -> str:
    h = hashlib.sha256()
    for s in samples:
        h.update(s.model_dump_json().encode())
    return h.hexdigest()
