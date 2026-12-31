import pytest

from forge.core.errors import DatasetError
from forge.data import store
from forge.tasks.base import Example


def _ex(i):
    return Example(id=str(i), group="g", messages=[{"role": "user", "content": "q"}], target="a")


def test_roundtrip_and_tamper_detection(tmp_path):
    store.write(tmp_path, "t", "v1", {}, {"train": [_ex(1)], "val": [_ex(2)], "test": [_ex(3)]})
    assert store.read_split(tmp_path, "t", "v1", "train")[0].id == "1"
    path = tmp_path / "t" / "v1" / "test.jsonl"
    path.write_text(path.read_text().replace('"a"', '"b"'))
    with pytest.raises(DatasetError):
        store.read_split(tmp_path, "t", "v1", "test")
