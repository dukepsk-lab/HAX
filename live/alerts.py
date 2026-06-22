"""Telegram alerts — logs every trade decision."""
import os

import requests

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")


def alert_telegram(side, score, p, size, symbol=""):
    direction = "LONG" if side > 0 else "SHORT"
    text = f"{symbol} {direction} | confluence={score:.2f} p_win={p:.2f} size={size:.4f}"
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[alert] {text}")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": text}, timeout=10)
