from src.retrieval.store import format_query_results


def test_query_results_preserve_passage_and_source_metadata():
    source = {"article_id": "article-1", "title": "A report", "url": "https://example.com"}
    result = {
        "ids": [["article-1:0"]],
        "documents": [["A retrieved passage."]],
        "metadatas": [[source]],
        "distances": [[0.12]],
    }
    hits = format_query_results(result)
    assert hits[0]["text"] == "A retrieved passage."
    assert hits[0]["metadata"] == source
    assert hits[0]["id"] == "article-1:0"


def test_empty_query_result_is_empty_list():
    assert format_query_results({"ids": []}) == []
