import time
from datetime import datetime

from src import bot
from src.market import IST


class FakeEngine:
    def __init__(self, chat_id="42"):
        self.cfg = {"telegram": {"chat_id": chat_id, "bot_token": "t", "enabled": True},
                    "watchlist": ["RELIANCE.NS"],
                    "signals": {"price_levels": {"levels": [{"ticker": "SBIN.NS", "above": 850}]}}}
        self.state = {}

    def get_state(self, k, d=None):
        return self.state.get(k, d)

    def set_state(self, k, v):
        self.state[k] = v

    def muted_until(self):
        return None


def _bot(monkeypatch):
    b = bot.CommandBot(FakeEngine())
    replies = []
    monkeypatch.setattr(b, "reply", lambda chat, text: replies.append((chat, text)))
    return b, replies


def _upd(chat, text, age=0):
    return {"update_id": 1, "message": {"chat": {"id": chat}, "text": text, "date": int(time.time() - age)}}


def test_strangers_only_learn_their_chat_id(sandbox, monkeypatch):
    b, replies = _bot(monkeypatch)
    b._handle_update(_upd(999, "/mute 1h"))
    assert replies == [(999, "This bot is private. Your chat id is <code>999</code>.")]
    assert "mute_until" not in b.engine.state


def test_old_backlog_is_ignored(sandbox, monkeypatch):
    b, replies = _bot(monkeypatch)
    b._handle_update(_upd(42, "/help", age=3600))
    assert replies == []


def test_mute_unmute_help_levels(sandbox, monkeypatch):
    b, replies = _bot(monkeypatch)
    b._handle_update(_upd(42, "/mute 30m"))
    assert "muted until" in replies[-1][1] and b.engine.state["mute_until"]
    b._handle_update(_upd(42, "/unmute"))
    assert b.engine.state["mute_until"] is None
    b._handle_update(_upd(42, "/help"))
    assert "/price" in replies[-1][1]
    b._handle_update(_upd(42, "/levels"))
    assert "SBIN: above ₹850" in replies[-1][1]
    b._handle_update(_upd(42, "/nope"))
    assert "Unknown command" in replies[-1][1]
    b._handle_update(_upd(42, "/level SBIN sideways 1"))
    assert "Usage" in replies[-1][1]


def test_parse_duration():
    now = datetime(2026, 11, 4, 10, 0, tzinfo=IST)
    assert bot.parse_duration("30m", now) == datetime(2026, 11, 4, 10, 30, tzinfo=IST)
    assert bot.parse_duration("2h", now) == datetime(2026, 11, 4, 12, 0, tzinfo=IST)
    assert bot.parse_duration("today", now).hour == 23
    assert bot.parse_duration("soon", now) is None
    assert bot._norm("tatasteel") == "TATASTEEL.NS" and bot._norm("^NSEI") == "^NSEI"
