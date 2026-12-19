"""Company profile and recent 8-K filings from the EDGAR submissions record."""

from __future__ import annotations

from datetime import date, timedelta

from ingest import edgar

ITEM_LABELS = {
    "1.01": "Entry into a material agreement",
    "1.02": "Termination of a material agreement",
    "2.01": "Completion of an acquisition or disposition",
    "2.02": "Results of operations (earnings)",
    "2.03": "New debt obligation",
    "2.05": "Restructuring or exit costs",
    "2.06": "Impairment",
    "3.02": "Unregistered sale of equity",
    "4.01": "Change in auditor",
    "5.02": "Officer or director change",
    "5.03": "Bylaw or charter amendment",
    "5.07": "Shareholder vote results",
    "7.01": "Regulation FD disclosure",
    "8.01": "Other events",
    "9.01": "Financial statements and exhibits",
}


def _record(cik: str) -> dict:
    return edgar._get(f"https://data.sec.gov/submissions/CIK{cik}.json")


def profile(cik: str) -> dict:
    rec = _record(cik)
    latest_10k = None
    recent = rec.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    for i, form in enumerate(forms):
        if form == "10-K":
            latest_10k = {
                "filed": recent["filingDate"][i],
                "url": _archive_url(cik, recent["accessionNumber"][i], recent["primaryDocument"][i]),
            }
            break
    return {
        "name": rec.get("name"),
        "sic_description": rec.get("sicDescription"),
        "state_of_incorporation": rec.get("stateOfIncorporation"),
        "fiscal_year_end": rec.get("fiscalYearEnd"),
        "latest_10k": latest_10k,
    }


def recent_8k(cik: str, days: int = 365) -> list[dict]:
    rec = _record(cik)
    recent = rec.get("filings", {}).get("recent", {})
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    out = []
    for i, form in enumerate(recent.get("form", [])):
        if form != "8-K" or recent["filingDate"][i] < cutoff:
            continue
        items = [c for c in (recent.get("items", [""] * len(recent["form"]))[i] or "").split(",") if c]
        out.append({
            "filed": recent["filingDate"][i],
            "items": [{"code": c, "label": ITEM_LABELS.get(c, "Other")} for c in items],
            "url": _archive_url(cik, recent["accessionNumber"][i], recent["primaryDocument"][i]),
        })
    return sorted(out, key=lambda x: x["filed"], reverse=True)


def _archive_url(cik: str, accession: str, document: str) -> str:
    folder = accession.replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{folder}/{document}"
