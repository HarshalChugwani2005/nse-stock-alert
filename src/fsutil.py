"""Atomic file I/O helpers to prevent truncated/corrupted JSON and CSV state files."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def atomic_write(path, text: str, encoding: str = "utf-8") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(path, obj, encoding: str = "utf-8", **json_kw) -> None:
    kw = {"indent": 2, "default": str, **json_kw}
    atomic_write(path, json.dumps(obj, **kw), encoding=encoding)


def read_json(path, default=None, encoding: str = "utf-8"):
    try:
        return json.loads(Path(path).read_text(encoding=encoding))
    except (OSError, ValueError):
        return default


def atomic_write_csv(df, path, **to_csv_kw) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            df.to_csv(f, **to_csv_kw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
