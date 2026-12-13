"""File identities and collision-safe artifact directories for the local research workflow."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


def file_checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, record: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


@contextmanager
def result_directory(parent: Path):
    """Publish a complete agreement/comparison together, only after successful writes."""
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / uuid4().hex
    with TemporaryDirectory(dir=parent, prefix=".pending-") as staging:
        yield Path(staging), destination
        Path(staging).rename(destination)
