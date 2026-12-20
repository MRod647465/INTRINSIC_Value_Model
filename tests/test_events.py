from ingest.events import ITEM_LABELS, _archive_url
from ingest.headlines import tone


def test_archive_url_strips_dashes_and_leading_zeros():
    url = _archive_url("0000021344", "0000021344-25-000011", "ko-20241231.htm")
    assert url == "https://www.sec.gov/Archives/edgar/data/21344/000002134425000011/ko-20241231.htm"


def test_known_item_codes_have_labels():
    assert ITEM_LABELS["2.02"].startswith("Results")


def test_tone_counts_positive_and_negative_words():
    assert tone(["Company beats estimates, raises guidance"]) == "positive"
    assert tone(["Shares fall after lawsuit and downgrade"]) == "negative"
    assert tone(["Company announces new office"]) == "neutral"


def test_shares_fallback_tags_present():
    from ingest.edgar import TAGS
    assert TAGS["shares_diluted"][0] == "WeightedAverageNumberOfDilutedSharesOutstanding"
    assert len(TAGS["shares_diluted"]) >= 2
