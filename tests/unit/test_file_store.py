"""Files on disk: a failed write and a delete leave no ``.partial`` file behind."""

import os
from pathlib import Path
from uuid import uuid4

import pytest

from research_assistant.documents.storage import FileStore
from research_assistant.errors import file_too_big


def test_a_write_that_fails_removes_its_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, document_id = FileStore(tmp_path), uuid4()

    def refuse(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(OSError):
        store.save(document_id, b"data")
    assert list(tmp_path.iterdir()) == []


def test_delete_removes_the_file_and_a_leftover_partial_file_and_may_run_twice(tmp_path: Path):
    store, document_id = FileStore(tmp_path), uuid4()
    store.save(document_id, b"data")
    (tmp_path / f"{document_id}.partial").write_bytes(b"half")
    store.delete(document_id)
    store.delete(document_id)
    assert list(tmp_path.iterdir()) == []


def test_the_size_limit_is_worded_in_one_place():
    assert file_too_big(5).message == "This file is larger than the 5 MB limit."
    assert file_too_big(5).status == 413
    source = Path(__file__).parents[2] / "src" / "research_assistant"
    found = [p for p in source.rglob("*.py") if "larger than the" in p.read_text(encoding="utf-8")]
    assert [p.name for p in found] == ["errors.py"]
