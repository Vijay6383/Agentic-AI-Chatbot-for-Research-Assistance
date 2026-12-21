"""Uploaded files on disk. A file is named after its document ID and nothing else."""

import os
from pathlib import Path
from uuid import UUID


class FileStore:
    def __init__(self, root: Path) -> None:
        self._root = root

    def path(self, document_id: UUID) -> Path:
        return self._root / str(document_id)

    def _partial(self, document_id: UUID) -> Path:
        return self._root / f"{document_id}.partial"

    def save(self, document_id: UUID, data: bytes) -> Path:
        """Write the file. It appears under its final name only when it is complete, and a write
        that fails leaves no half-written file behind."""
        target = self.path(document_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = self._partial(document_id)
        try:
            partial.write_bytes(data)
            os.replace(partial, target)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        return target

    def delete(self, document_id: UUID) -> None:
        """Remove the file and a half-written one. Safe to run twice."""
        self._partial(document_id).unlink(missing_ok=True)
        self.path(document_id).unlink(missing_ok=True)
