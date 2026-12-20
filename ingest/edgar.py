"""SEC EDGAR fetcher: ticker -> CIK -> annual financial facts.

SEC requires a descriptive User-Agent and asks for no more than about 10 requests per second.
"""

from __future__ import annotations

import os
import time

import requests

USER_AGENT = os.environ.get(
    "SEC_USER_AGENT", "IntrinsicValueModel research (set SEC_USER_AGENT to your contact email)"
)
HEADERS = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"}

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

# Candidate XBRL tags, tried in order. The first tag with data wins, and the tag used is recorded.
TAGS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss"],
    "eps_diluted": ["EarningsPerShareDiluted"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "equity": ["StockholdersEquity"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "debt_long_term": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "shares_diluted": ["WeightedAverageNumberOfDilutedSharesOutstanding",
                       "WeightedAverageNumberOfSharesOutstandingBasic", "CommonStockSharesOutstanding"],
    "da": ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
           "Depreciation"],
    "sbc": ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"],
    "tax_expense": ["IncomeTaxExpenseBenefit"],
    "pretax_income": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                      "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
    "dividends": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
}

_last_call = 0.0


def _get(url: str) -> dict:
    global _last_call
    wait = 0.12 - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.time()
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


def ticker_to_cik(ticker: str) -> str:
    """Return the 10-digit zero-padded CIK for a ticker, or raise KeyError."""
    data = _get(TICKERS_URL)
    target = ticker.upper().replace(".", "-")
    for row in data.values():
        if row["ticker"].upper() == target:
            return str(row["cik_str"]).zfill(10)
    raise KeyError(f"Ticker not found in SEC list: {ticker}")


def fetch_facts(cik: str) -> dict:
    return _get(FACTS_URL.format(cik=cik))


def annual_series(facts: dict, tag: str, unit: str = "USD") -> dict[int, float]:
    """Return {fiscal_year: value} for 10-K annual (FY) values of one tag."""
    try:
        entries = facts["facts"]["us-gaap"][tag]["units"][unit]
    except KeyError:
        return {}
    out: dict[int, float] = {}
    for e in entries:
        if e.get("form") == "10-K" and e.get("fp") == "FY" and e.get("fy"):
            out[int(e["fy"])] = float(e["val"])
    return out


def extract_metric(facts: dict, metric: str, unit: str = "USD") -> tuple[dict[int, float], str | None]:
    """Merge annual values across every candidate tag for a metric.

    Companies switch tags over time (for example, Revenues then RevenueFromContract...),
    so each year takes its value from the first candidate tag that reports it.
    Returns (series, tags_used) where tags_used lists the tags that contributed.
    """
    merged: dict[int, float] = {}
    used: list[str] = []
    for tag in TAGS[metric]:
        series = annual_series(facts, tag, unit)
        new_years = {y: v for y, v in series.items() if y not in merged}
        if new_years:
            merged.update(new_years)
            used.append(tag)
    return merged, ("+".join(used) if used else None)


def fetch_sic(cik: str) -> int | None:
    """SIC industry code from the EDGAR submissions record, or None if absent."""
    data = _get(f"https://data.sec.gov/submissions/CIK{cik}.json")
    sic = data.get("sic")
    try:
        return int(sic) if sic not in (None, "") else None
    except ValueError:
        return None
