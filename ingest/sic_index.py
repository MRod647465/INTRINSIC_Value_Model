"""Builds docs/data/sic_index.json: ticker -> {cik, sic} for every SEC ticker.

This takes about 20 minutes (one SEC request per company, rate limited), so it runs weekly in
its own workflow rather than inside each report build.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ingest import edgar

OUT = Path("docs/data/sic_index.json")


def build() -> None:
    tickers = edgar._get(edgar.TICKERS_URL)
    index: dict[str, dict] = {}
    for n, row in enumerate(tickers.values(), start=1):
        cik = str(row["cik_str"]).zfill(10)
        sym = row["ticker"].upper()
        try:
            sic = edgar.fetch_sic(cik)
        except Exception as exc:  # one bad record should not stop the whole index
            print(f"skip {sym}: {exc}", file=sys.stderr)
            continue
        if sic is not None:
            index[sym] = {"cik": cik, "sic": sic}
        if n % 500 == 0:
            print(f"{n} processed, {len(index)} with SIC", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(sorted(index.items())), separators=(",", ":")))
    print(f"Wrote {OUT} with {len(index)} tickers")


if __name__ == "__main__":
    build()
