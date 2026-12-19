"""Recent headlines from GDELT (free, no key) and a simple word-count tone label.

The tone label is a rough indicator for context only. It does not feed the valuation."""

from __future__ import annotations

import requests

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
POSITIVE = {"beat", "beats", "growth", "record", "surge", "gain", "gains", "upgrade", "strong", "profit",
            "raises", "raised", "wins", "rally", "rises", "outperform", "expands", "approval"}
NEGATIVE = {"miss", "misses", "cut", "cuts", "lawsuit", "probe", "fall", "falls", "drop", "drops", "loss",
            "losses", "downgrade", "weak", "recall", "fraud", "decline", "declines", "plunge", "sues", "warning"}


def tone(titles: list[str]) -> str:
    pos = neg = 0
    for t in titles:
        words = {w.strip(".,:;!?'\"()").lower() for w in t.split()}
        pos += len(words & POSITIVE)
        neg += len(words & NEGATIVE)
    if pos == neg:
        return "neutral"
    return "positive" if pos > neg else "negative"


def fetch(query: str, limit: int = 8) -> dict:
    try:
        resp = requests.get(GDELT_URL, params={
            "query": query, "mode": "artlist", "format": "json", "maxrecords": limit,
            "timespan": "30d", "sort": "datedesc",
        }, timeout=30)
        resp.raise_for_status()
        articles = resp.json().get("articles", []) or []
    except Exception as exc:
        return {"items": [], "tone": None, "error": f"{type(exc).__name__}: {str(exc)[:80]}"}
    items = [{"title": a.get("title", ""), "source": a.get("domain", ""),
              "date": a.get("seendate", "")[:8], "url": a.get("url", "")} for a in articles]
    return {"items": items, "tone": tone([i["title"] for i in items]), "error": None}
