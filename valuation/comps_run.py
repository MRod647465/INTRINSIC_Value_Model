"""Runs the comps engine for one company: finds same-SIC peers, pulls their financials and
prices, scores similarity, and returns peer multiples and implied values.

Network-using. The math lives in valuation.comps."""

from __future__ import annotations

import json
from pathlib import Path

from valuation import comps as cp

INDEX = Path("docs/data/sic_index.json")
MAX_CANDIDATES = 30
MAX_PEERS = 10
MIN_SCORE = 50.0


def candidates(sic: int, ticker: str, index: dict[str, dict]) -> list[tuple[str, dict]]:
    same = [(t, v) for t, v in index.items() if v["sic"] == sic and t != ticker]
    if len(same) < 4:
        prefix = sic // 100
        same = [(t, v) for t, v in index.items() if v["sic"] // 100 == prefix and t != ticker]
    return sorted(same)[:MAX_CANDIDATES]


def run(ticker: str, sic: int | None, target_metrics: dict, price: float, shares: float,
        net_debt: float, target_features: dict | None) -> dict:
    from ingest import edgar, market

    if sic is None or target_features is None:
        return {"status": "not available", "reason": "Missing SIC code or financial data."}
    if not INDEX.exists():
        return {"status": "not available", "reason": "SIC index not built yet."}
    index = json.loads(INDEX.read_text())
    pool = candidates(sic, ticker, index)
    if not pool:
        return {"status": "not available", "reason": f"No other companies share SIC {sic}."}

    from ingest import market as mk
    try:
        prices = mk.latest_prices_bulk([sym for sym, _ in pool])
        price_error = None
    except Exception as exc:
        prices, price_error = {}, f"{type(exc).__name__}: {str(exc)[:80]}"

    peers, skipped = [], 0
    skip_reasons: dict[str, int] = {}

    def skip(reason: str) -> None:
        nonlocal skipped
        skipped += 1
        skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
    for sym, info in pool:
        try:
            facts = edgar.fetch_facts(info["cik"])
            metrics = {}
            for name in ("revenue", "operating_income", "da", "capex", "eps_diluted",
                         "equity", "cash", "debt_long_term", "shares_diluted"):
                unit = "shares" if name == "shares_diluted" else ("USD/shares" if name == "eps_diluted" else "USD")
                metrics[name] = edgar.extract_metric(facts, name, unit)[0]
            px = prices.get(sym)
            if px is None:
                skip("no price from bulk request" + (f" ({price_error})" if price_error else ""))
                continue
            sh = metrics["shares_diluted"][max(metrics["shares_diluted"])] if metrics["shares_diluted"] else None
            if not sh or px <= 0:
                skip("no shares or price")
                continue
            debt = metrics["debt_long_term"][max(metrics["debt_long_term"])] if metrics["debt_long_term"] else 0.0
            cash = metrics["cash"][max(metrics["cash"])] if metrics["cash"] else 0.0
            nd = debt - cash
            f = cp.features(metrics, px * sh, nd)
            if f is None:
                skip("missing revenue or operating data")
                continue
            score = cp.similarity(target_features, f)
            peers.append({"ticker": sym, "score": round(score, 1), "features": f,
                          "multiples": cp.multiples(metrics, px, sh, nd)})
        except Exception as exc:
            skip(f"{type(exc).__name__}: {str(exc)[:80]}")
            continue

    peers = [p for p in sorted(peers, key=lambda x: -x["score"]) if p["score"] >= MIN_SCORE][:MAX_PEERS]
    if not peers:
        return {"status": "not available", "reason": "No peers passed the similarity threshold.",
                "candidates_checked": len(pool), "skipped": skipped, "skip_reasons": skip_reasons}

    peer_stats = {m: cp.stats([p["multiples"][m] for p in peers]) for m in cp.MULTIPLES}
    target_inputs = {
        "eps": target_metrics["eps"], "ebitda": target_metrics["ebitda"],
        "revenue": target_metrics["revenue"], "bvps": target_metrics["bvps"],
        "net_debt": net_debt, "shares": shares,
    }
    implied = cp.implied_values(target_inputs, peer_stats)
    value = cp.comps_value(implied)
    avg_score = sum(p["score"] for p in peers) / len(peers)
    return {
        "status": "ok",
        "peer_count": len(peers),
        "candidates_checked": len(pool),
        "skipped": skipped,
        "skip_reasons": skip_reasons,
        "average_similarity": round(avg_score, 1),
        "confidence": cp.confidence(len(peers), avg_score),
        "peers": [{"ticker": p["ticker"], "similarity": p["score"], **{k: p["multiples"][k] for k in cp.MULTIPLES}} for p in peers],
        "peer_stats": peer_stats,
        "implied": implied,
        "value": value,
        "method": "Peers share the SIC code and are ranked by financial similarity (growth, EBITDA margin, leverage, capex intensity, size). Stage 2 adds business-description and segment similarity for true pure-play ranking.",
    }
