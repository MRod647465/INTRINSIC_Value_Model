# INTRINSIC Value Model

Intrinsic value estimates for US-listed equities that file with the SEC.

Built from SEC EDGAR filings, Alpha Vantage prices, FRED rates, and Kenneth French and Damodaran data.

**Not investment advice.** Estimates depend on assumptions that may be wrong.

## Layout

- `ingest/`: data fetchers (EDGAR, prices, FRED, factor data)
- `valuation/`: DCF, Graham, residual income, multiples, comps, Monte Carlo
- `site/`: static front end (GitHub Pages)
- `data/`: generated reports (JSON)
- `tests/`: model tests
- `.github/workflows/`: scheduled and manual report builds

## Secrets

Set in Settings → Secrets and variables → Actions:
- `ALPHAVANTAGE_API_KEY`
- `FRED_API_KEY`
