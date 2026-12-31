"""Versioned example datasets on disk: `<root>/<task>/<version>/{train,val,test}.jsonl` + `manifest.json`.

The manifest records the generator spec, which groups (templates / scenarios) each split holds and a sha256 per
split, so a training run can log exactly which data it saw and a changed file is caught on read.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from forge.core.errors import DatasetError
from forge.tasks.base import Example

SPLITS = ("train", "val", "test")


class Manifest(BaseModel):
    task: str
    version: str
    spec: dict[str, Any]
    groups: dict[str, list[str]]
    counts: dict[str, int]
    sha256: dict[str, str]


def digest(examples: list[Example]) -> str:
    h = hashlib.sha256()
    for e in examples:
        h.update(e.model_dump_json().encode())
    return h.hexdigest()


def write(root: Path, task: str, version: str, spec: dict[str, Any], splits: dict[str, list[Example]]) -> Path:
    if set(splits) != set(SPLITS):
        raise DatasetError(f"expected splits {SPLITS}, got {sorted(splits)}")
    target = root / task / version
    target.mkdir(parents=True, exist_ok=True)
    for name, examples in splits.items():
        (target / f"{name}.jsonl").write_text("".join(e.model_dump_json() + "\n" for e in examples), "utf-8")
    manifest = Manifest(
        task=task,
        version=version,
        spec=spec,
        groups={k: sorted({e.group for e in v}) for k, v in splits.items()},
        counts={k: len(v) for k, v in splits.items()},
        sha256={k: digest(v) for k, v in splits.items()},
    )
    (target / "manifest.json").write_text(manifest.model_dump_json(indent=2), "utf-8")
    return target


def read_manifest(root: Path, task: str, version: str) -> Manifest:
    path = root / task / version / "manifest.json"
    if not path.exists():
        raise DatasetError(f"dataset {task}/{version} not found under {root}; run `forge data {task}`")
    return Manifest.model_validate_json(path.read_text("utf-8"))


def read_split(root: Path, task: str, version: str, split: str) -> list[Example]:
    if split not in SPLITS:
        raise DatasetError(f"unknown split {split!r}")
    manifest = read_manifest(root, task, version)
    lines = (root / task / version / f"{split}.jsonl").read_text("utf-8").splitlines()
    examples = [Example.model_validate(json.loads(line)) for line in lines if line]
    if digest(examples) != manifest.sha256[split]:
        raise DatasetError(f"{task}/{version}/{split}.jsonl does not match its manifest hash")
    return examples
