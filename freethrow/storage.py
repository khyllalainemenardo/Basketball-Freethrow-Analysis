"""Offline backup and restore into a new workstation directory."""

import json
import shutil
import sqlite3
from contextlib import contextmanager, nullcontext
from pathlib import Path

from freethrow.provenance import file_checksum


@contextmanager
def exclusive(root):
    path = root.with_name(root.name + ".maintenance")
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=0)
    try:
        db.execute("BEGIN EXCLUSIVE")
    except sqlite3.OperationalError:
        db.close()
        raise ValueError(
            "Close the application or other maintenance operation first"
        ) from None
    try:
        yield
    finally:
        db.close()


def inventory(folder):
    result = {}
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise ValueError("Backup contains a symbolic link")
        if path.is_file() and path != folder / "manifest.json":
            result[path.relative_to(folder).as_posix()] = file_checksum(path)
    return result


def snapshot(root, destination, restore=False):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.exists() or root == destination or root in destination.parents:
        raise ValueError("Choose a new destination outside the source")
    if restore:
        manifest = json.loads((root / "manifest.json").read_text())
        if inventory(root) != manifest:
            raise ValueError("Backup checksum mismatch")
        source = root / "web"
    else:
        source = root
    db_path = source.with_name(source.name + ".sqlite3")
    if not db_path.is_file():
        raise ValueError("Missing registry database")
    with nullcontext() if restore else exclusive(source):
        destination.mkdir(parents=True, mode=0o700)
        try:
            if source.exists():
                inventory(source)
                shutil.copytree(source, destination / "web")
            target = destination / "web.sqlite3"
            with sqlite3.connect(db_path) as src, sqlite3.connect(target) as db:
                src.backup(db)
                db.execute("DELETE FROM sessions")
                if (
                    db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
                    or db.execute("PRAGMA foreign_key_check").fetchone()
                ):
                    raise ValueError("Database integrity check failed")
            target.chmod(0o600)
            if not restore:
                (destination / "manifest.json").write_text(
                    json.dumps(inventory(destination), indent=2)
                )
        except BaseException:
            shutil.rmtree(destination)
            raise
