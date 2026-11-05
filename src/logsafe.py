"""Keeps secrets out of log files.

Telegram puts the bot token in the request URL (https://api.telegram.org/bot<TOKEN>/sendMessage),
so any network error message contains it. Every log record goes through redact() before it is
written, whichever module logged it.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

_PATTERNS = [
    (re.compile(r"bot\d{6,12}:[A-Za-z0-9_-]{20,}"), "bot<redacted>"),          # Telegram token in URLs
    (re.compile(r"\b\d{6,12}:AA[A-Za-z0-9_-]{30,}\b"), "<redacted-token>"),    # bare Telegram token
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{20,}", re.I), r"\1<redacted>"),    # Upstox access token
    (re.compile(r"((?:client_secret|api_secret|access_token|code)=)[^&\s'\"]+", re.I), r"\1<redacted>"),
]


def redact(text: str) -> str:
    for pat, repl in _PATTERNS:
        text = pat.sub(repl, text)
    return text


class RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        clean = redact(msg)
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        if clean != msg:
            record.msg, record.args = clean, None
        return True


def install(handlers: list[logging.Handler] | None = None) -> None:
    """Adds the filter to the given handlers (default: the root logger's handlers)."""
    for h in handlers if handlers is not None else logging.getLogger().handlers:
        if not any(isinstance(f, RedactFilter) for f in h.filters):
            h.addFilter(RedactFilter())


def scrub_files(log_dir: Path) -> int:
    """Redacts secrets already written to old log files. Returns how many files changed."""
    changed = 0
    for f in sorted(log_dir.glob("*.log*")):
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        clean = redact(text)
        if clean != text:
            try:
                f.write_text(clean, encoding="utf-8")
                changed += 1
            except OSError:
                pass  # file in use by another process: it is scrubbed on the next start
    return changed
