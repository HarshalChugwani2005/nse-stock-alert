"""Which code is running, and whether the code on disk has changed since the engine started.

A merge or `git pull` changes the files but not the running engine: Python loaded the old code at
start, so fixes only take effect after a restart. CodeWatch fingerprints the source files at start
and compares every few minutes; the engine sends one Telegram message when they differ.
"""
from __future__ import annotations

import hashlib
import logging
import subprocess
import time
from pathlib import Path

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
CHECK_SECONDS = 300
RESTART_HOW = ("Restart the engine to load it: on a server  bash deploy/update.sh --restart ; "
               "on the PC  Ctrl+C, then start.bat.")


def source_files(root: Path = ROOT) -> list[Path]:
    """The Python files the engine and dashboard run from."""
    files = [root / "app.py", root / "dashboard.py"] + sorted((root / "src").glob("*.py"))
    return [f for f in files if f.is_file()]


def fingerprint(root: Path = ROOT) -> str:
    """Hash of every source file's path and contents (line endings normalised, so a checkout with
    different line endings doesn't count as a change)."""
    h = hashlib.sha1()
    for f in source_files(root):
        try:
            data = f.read_bytes().replace(b"\r\n", b"\n")
        except OSError:
            continue
        h.update(f.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(data)
    return h.hexdigest()[:12]


def _git(root: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def git_info(root: Path = ROOT) -> dict:
    """{'commit', 'branch', 'date', 'dirty'} of the working copy, or {} without git."""
    commit = _git(root, "rev-parse", "--short", "HEAD")
    if not commit:
        return {}
    status = _git(root, "status", "--porcelain", "--", "app.py", "dashboard.py", "src")
    return {"commit": commit, "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD") or "?",
            "date": (_git(root, "log", "-1", "--format=%cd", "--date=format:%Y-%m-%d %H:%M") or ""),
            "dirty": bool(status)}


def describe(info: dict) -> str:
    """'abc1234 on main (2026-11-09 12:18)', '+ uncommitted changes' when the source files differ."""
    if not info:
        return "unknown (no git)"
    out = f"{info['commit']} on {info['branch']}"
    if info.get("date"):
        out += f" ({info['date']})"
    if info.get("dirty"):
        out += " + uncommitted changes"
    return out


class CodeWatch:
    """Remembers the code the engine started with; check() returns a warning once per new version."""

    def __init__(self, root: Path = ROOT):
        self.root = root
        self.running_fp = fingerprint(root)
        self.running = git_info(root)
        self.started = time.time()
        self._warned_fp: str | None = None
        self._next_check = time.time() + CHECK_SECONDS

    def disk(self) -> tuple[str, dict]:
        return fingerprint(self.root), git_info(self.root)

    def changed(self) -> bool:
        return fingerprint(self.root) != self.running_fp

    def check(self, now: float | None = None) -> str | None:
        """At most every CHECK_SECONDS: a Telegram text if the source on disk differs from the code
        running and this version hasn't been reported yet, else None."""
        now = time.time() if now is None else now
        if now < self._next_check:
            return None
        self._next_check = now + CHECK_SECONDS
        fp = fingerprint(self.root)
        if fp == self.running_fp or fp == self._warned_fp:
            return None
        self._warned_fp = fp
        disk = describe(git_info(self.root))
        log.warning("Source code changed on disk (now %s, running %s): restart to load it.",
                    disk, describe(self.running))
        return ("♻️ <b>New code on disk</b>, not loaded yet.\n"
                f"Running: {describe(self.running)}\nOn disk: {disk}\n"
                + RESTART_HOW)

    def status_text(self) -> str:
        """For /version and /status."""
        fp, info = self.disk()
        lines = [f"Running: {describe(self.running)}"]
        if fp != self.running_fp:
            lines.append(f"⚠️ On disk: {describe(info)}. {RESTART_HOW}")
        else:
            lines.append("Code on disk is the same: nothing to restart.")
        return "\n".join(lines)
