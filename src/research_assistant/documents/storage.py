"""Uploaded files on disk. A file is named after its document ID and nothing else."""

import os
from pathlib import Path
from uuid import UUID


class FileStore:
    def __init__(self, root: Path) -> None:
        self._root = root

    def path(self, document_id: UUID) -> Path:
        return self._root / str(document_id)

    def save(self, document_id: UUID, data: bytes) -> Path:
        """Write the file. It appears under its final name only when it is complete."""
        target = self.path(document_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.partial")
        partial.write_bytes(data)
        os.replace(partial, target)
        return target

    def delete(self, document_id: UUID) -> None:
        self.path(document_id).unlink(missing_ok=True)
