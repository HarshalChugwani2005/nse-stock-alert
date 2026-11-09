"""Code version: fingerprint, the restart warning, /version and the real repository."""
import time

from src import bot, version


def _tree(root):
    (root / "src").mkdir()
    (root / "app.py").write_text("print('app')\n")
    (root / "dashboard.py").write_text("x = 1\n")
    (root / "src" / "live.py").write_text("y = 2\n")
    return root


def test_fingerprint_ignores_line_endings_but_not_edits(tmp_path):
    root = _tree(tmp_path)
    fp = version.fingerprint(root)
    (root / "src" / "live.py").write_bytes(b"y = 2\r\n")
    assert version.fingerprint(root) == fp
    (root / "src" / "live.py").write_text("y = 3\n")
    assert version.fingerprint(root) != fp


def test_restart_warning_once_per_new_version(tmp_path):
    root = _tree(tmp_path)
    w = version.CodeWatch(root)
    now = time.time()
    assert w.check(now + version.CHECK_SECONDS + 1) is None  # unchanged
    (root / "src" / "live.py").write_text("y = 3\n")
    assert w.check(now + version.CHECK_SECONDS + 2) is None  # checked a moment ago: waits
    msg = w.check(now + 3 * version.CHECK_SECONDS)
    assert msg and "New code on disk" in msg and "Restart the engine" in msg
    assert w.check(now + 5 * version.CHECK_SECONDS) is None  # same new version: told once
    assert w.changed() and "Restart the engine" in w.status_text()
    (root / "src" / "live.py").write_text("y = 4\n")
    assert w.check(now + 7 * version.CHECK_SECONDS)  # another change: told again
    (root / "src" / "live.py").write_text("y = 2\n")
    assert not w.changed()  # back to the running code


def test_describe():
    assert version.describe({}) == "unknown (no git)"
    info = {"commit": "abc1234", "branch": "main", "date": "2026-11-09 12:18", "dirty": True}
    assert version.describe(info) == "abc1234 on main (2026-11-09 12:18) + uncommitted changes"


def test_this_repository_has_a_version():
    w = version.CodeWatch()
    assert len(w.running_fp) == 12 and not w.changed()
    if w.running:  # git is available
        assert len(w.running["commit"]) >= 7


def test_version_command(sandbox, monkeypatch, tmp_path):
    from tests.test_bot import FakeEngine
    eng = FakeEngine()
    eng.code = version.CodeWatch(_tree(tmp_path))
    b = bot.CommandBot(eng)
    assert "nothing to restart" in b.cmd_version([])
    (tmp_path / "app.py").write_text("print('new')\n")
    assert "Restart the engine" in b.cmd_version([])
    assert "/version" in bot.HELP
