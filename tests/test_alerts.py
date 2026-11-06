import json
from datetime import datetime, timedelta

from src import alerts
from src.market import IST

CFG = {"live": {"alert_cooldown_minutes": 30}, "telegram": {"enabled": True}}


def _sig(key, once=False, ticker="RELIANCE.NS"):
    return {"ticker": ticker, "kind": "rsi", "direction": "up", "price": 100.0, "message": key,
            "key": key, "once_per_day": once}


def test_once_per_day_and_cooldown(sandbox):
    am = alerts.AlertManager(CFG)
    now = datetime(2026, 11, 4, 11, 0, tzinfo=IST)
    am.sent = {"day": now - timedelta(hours=2), "norm": now - timedelta(hours=2), "recent": now - timedelta(minutes=5)}
    assert not am.should_send(_sig("day", once=True), now)
    assert am.should_send(_sig("day", once=True), now + timedelta(days=1))
    assert am.should_send(_sig("norm"), now)
    assert not am.should_send(_sig("recent"), now)


def test_emit_batches_into_one_message(sandbox):
    am = alerts.AlertManager(CFG)
    sent = am.emit([_sig("a"), _sig("b", ticker="TCS.NS"), _sig("c", ticker="INFY.NS")])
    assert len(sent) == 3
    assert len(sandbox["sent"]) == 1 and "3 alerts" in sandbox["sent"][0]
    assert am.emit([_sig("a")]) == []  # cooldown
    assert alerts.alerts_today() == 3


def test_muted_alerts_are_logged_not_sent(sandbox):
    am = alerts.AlertManager(CFG)
    am.emit([_sig("m")], muted=True)
    assert sandbox["sent"] == []
    assert "[muted]" in alerts.ALERT_LOG.read_text(encoding="utf-8")


def test_cooldown_file_is_pruned(sandbox):
    old = (datetime.now(IST) - timedelta(days=3)).isoformat()
    alerts.COOLDOWN_FILE.write_text(json.dumps({"stale": old}))
    am = alerts.AlertManager(CFG)
    am.emit([_sig("fresh")])
    kept = json.loads(alerts.COOLDOWN_FILE.read_text())
    assert "stale" not in kept and "fresh" in kept


def test_split_message_is_lossless():
    text = "\n".join(f"<b>line {i}</b> " + "x" * 80 for i in range(200))
    parts = alerts._split_message(text)
    assert len(parts) > 1 and all(len(p) <= alerts.TG_MAX_CHARS for p in parts)
    assert "\n".join(parts) == text


def test_rejected_html_is_resent_as_plain_text(monkeypatch):
    sent = []

    class R:
        def __init__(self, code, text=""):
            self.status_code, self.text = code, text

    def fake_post(url, data, timeout):
        sent.append(data)
        if "parse_mode" in data:
            return R(400, '{"ok":false,"description":"Bad Request: can\'t parse entities: Unsupported start tag"}')
        return R(200)

    monkeypatch.setattr(alerts.requests, "post", fake_post)
    assert alerts._post("tok", "chat", "<b>SELL</b> · EMA9 < EMA21 &amp; more") is True
    assert len(sent) == 2 and "parse_mode" not in sent[1]
    assert sent[1]["text"] == "SELL · EMA9 < EMA21 & more"


def test_verdict_reasons_are_escaped():
    from src.verdict import one_line
    s = one_line({"action": "SELL", "score": -3, "reasons": ["EMA9 < EMA21"], "stop": None})
    assert "EMA9 &lt; EMA21" in s
