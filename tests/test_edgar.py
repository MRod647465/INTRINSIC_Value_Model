from ingest.edgar import extract_metric

# Synthetic facts (not real company data) to test the tag fallback logic.
FAKE = {"facts": {"us-gaap": {
    "SalesRevenueNet": {"units": {"USD": [
        {"form": "10-K", "fp": "FY", "fy": 2023, "val": 100.0},
        {"form": "10-Q", "fp": "Q1", "fy": 2024, "val": 30.0},
    ]}},
}}}


def test_falls_back_to_later_tag():
    series, tag = extract_metric(FAKE, "revenue")
    assert tag == "SalesRevenueNet"
    assert series == {2023: 100.0}


def test_missing_metric_returns_none_tag():
    series, tag = extract_metric(FAKE, "cfo")
    assert series == {} and tag is None


def test_merges_years_across_tags():
    facts = {"facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [{"form": "10-K", "fp": "FY", "fy": 2018, "val": 1.0}]}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
            {"form": "10-K", "fp": "FY", "fy": 2018, "val": 2.0},
            {"form": "10-K", "fp": "FY", "fy": 2024, "val": 3.0}]}},
    }}}
    series, tag = extract_metric(facts, "revenue")
    assert series == {2018: 1.0, 2024: 3.0}
    assert tag == "Revenues+RevenueFromContractWithCustomerExcludingAssessedTax"
