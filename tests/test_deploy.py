"""Server deployment files: the systemd units get every placeholder filled, run the right commands,
and the dashboard never listens on a public address by default."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEPLOY = ROOT / "deploy"


def _fill(text, address="127.0.0.1"):
    return (text.replace("@USER@", "nse").replace("@DIR@", "/home/nse/nse-stock-alert")
            .replace("@ADDRESS@", address))


def test_units_have_no_placeholders_left_and_run_the_app():
    for name, cmd in (("nse-engine.service", "app.py live"), ("nse-dashboard.service", "streamlit run dashboard.py")):
        unit = _fill((DEPLOY / name).read_text(encoding="utf-8"))
        assert not re.search(r"@[A-Z]+@", unit), name
        assert "ExecStart=/home/nse/nse-stock-alert/.venv/bin/python" in unit and cmd in unit
        assert "User=nse" in unit and "Restart=always" in unit and "Environment=TZ=Asia/Kolkata" in unit
        assert "WantedBy=multi-user.target" in unit


def test_dashboard_binds_to_the_given_private_address():
    unit = _fill((DEPLOY / "nse-dashboard.service").read_text(encoding="utf-8"))
    assert "--server.address 127.0.0.1" in unit and "--server.headless true" in unit
    setup = (DEPLOY / "setup.sh").read_text(encoding="utf-8")
    assert 'ADDRESS=${DASHBOARD_ADDRESS:-127.0.0.1}' in setup
    assert "127.0.0.1|localhost|100.*" in setup  # anything else is refused


def test_engine_stops_like_ctrl_c():
    unit = (DEPLOY / "nse-engine.service").read_text(encoding="utf-8")
    assert "KillSignal=SIGINT" in unit  # the engine's KeyboardInterrupt path closes the stream and bot


def test_scripts_use_unix_line_endings_in_git():
    attrs = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.sh text eol=lf" in attrs and "*.service text eol=lf" in attrs


def test_update_only_restarts_after_tests_pass():
    upd = (DEPLOY / "update.sh").read_text(encoding="utf-8")
    assert upd.index("pytest") < upd.index("systemctl restart")
    assert "git pull --ff-only" in upd
