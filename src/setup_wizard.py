"""Interactive first-run setup: Telegram bot token + auto-detected chat id."""
from __future__ import annotations

import time

import requests

from .config import load_config, save_config  # noqa: F401  (save_config re-exported for the dashboard)


def is_configured(cfg: dict) -> bool:
    tg = cfg.get("telegram", {})
    return bool(tg.get("bot_token")) and bool(tg.get("chat_id"))


def check_token(token: str) -> str | None:
    """Returns the bot's username if the token is valid."""
    try:
        r = requests.get(f"https://api.telegram.org/bot{token}/getMe", timeout=15).json()
        return r["result"]["username"] if r.get("ok") else None
    except Exception:
        return None


def find_chat_id(token: str, wait_seconds: int = 120) -> str | None:
    """Waits for the user to message the bot, then returns their chat id."""
    import json
    from .config import STATE_DIR
    seen = STATE_DIR / "last_seen_chat.json"  # written by the running engine's command thread
    start = time.time()
    end = start + wait_seconds
    while time.time() < end:
        try:
            s = json.loads(seen.read_text())
            if s.get("at", 0) >= start - 5:
                return str(s["chat_id"])
        except Exception:
            pass
        try:
            r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=15).json()
            for upd in reversed(r.get("result", [])):
                msg = upd.get("message") or upd.get("channel_post") or {}
                if msg.get("chat", {}).get("id"):
                    return str(msg["chat"]["id"])
        except Exception:
            pass
        time.sleep(3)
    return None


def run():
    cfg = load_config()
    print("\n=== NSE Stock Alert – setup ===\n")
    print("Step 1. In Telegram, open @BotFather, send /newbot and follow the prompts.")
    print("        BotFather gives you a token like 123456789:AAH...\n")
    while True:
        token = input("Paste your bot token (or press Enter to skip Telegram for now): ").strip()
        if not token:
            cfg["telegram"]["enabled"] = False
            save_config(cfg)
            print("\nTelegram skipped. Alerts will still appear on the dashboard. "
                  "Run  python app.py setup  any time to add it.")
            return
        name = check_token(token)
        if name:
            print(f"   ✓ Token OK – your bot is @{name}")
            break
        print("   ✗ That token didn't work. Copy it again from BotFather.")

    print(f"\nStep 2. Open https://t.me/{name} in Telegram and send it any message (e.g. hi).")
    print("        Waiting up to 2 minutes…")
    chat = find_chat_id(token)
    if not chat:
        chat = input("   Didn't see a message. Type your chat id manually (or Enter to retry later): ").strip()
        if not chat:
            print("   Setup not finished. Run  python app.py setup  again.")
            return
    print(f"   ✓ Found your chat id: {chat}")
    cfg["telegram"].update(enabled=True, bot_token=token, chat_id=chat)
    save_config(cfg)
    from .alerts import send_telegram
    ok = send_telegram(load_config(), "✅ NSE Stock Alert is connected. You'll get alerts here.")
    print("\n   ✓ Test message sent – check Telegram." if ok else "\n   ✗ Couldn't send a test message.")
    print("\nSetup saved (token and chat id are in .env, kept out of config.yaml).\n")
