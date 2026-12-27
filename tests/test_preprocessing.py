from src.preprocessing.text import chunk_text, clean_text
from src.ingestion.articles import article_from_text


def test_clean_text_normalizes_whitespace():
    assert clean_text("  one\r\n\r\n\r\ntwo\x00  ") == "one\n\ntwo"


def test_chunk_text_respects_size_and_overlap():
    chunks = chunk_text("one two three four five six seven", chunk_size=4, overlap=1)
    assert chunks == ["one two three four", "four five six seven"]


def test_chunk_text_empty_and_invalid_options():
    assert chunk_text("  ") == []
    try:
        chunk_text("words", chunk_size=3, overlap=3)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("invalid overlap should be rejected")


def test_article_revisions_and_source_metadata_get_distinct_ids():
    original = article_from_text("First report text", title="Report", url="https://news.example/story")
    revised = article_from_text("Updated report text", title="Report", url="https://news.example/story")
    retitled = article_from_text("First report text", title="Updated title", url="https://news.example/story")
    assert original.id != revised.id
    assert original.id != retitled.id


def test_article_rejects_non_http_source_urls():
    try:
        article_from_text("Article body", url="javascript:alert(1)")
    except ValueError as exc:
        assert "http://" in str(exc)
    else:
        raise AssertionError("unsafe source URL should be rejected")
