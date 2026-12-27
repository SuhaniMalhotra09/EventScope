from src.models import Article, ArticleAnalysis
from src.persistence.analyses import AnalysisRepository
from src.retrieval.store import ArticleStore, join_article_chunks


def test_analysis_repository_round_trips_article_and_analysis(tmp_path):
    repository = AnalysisRepository(tmp_path / "analyses.json")
    first = Article(id="article-1", title="First report", text="Original text")
    first_analysis = ArticleAnalysis(summary="First summary", entities=["City"])
    second = Article(id="article-2", title="Second report", text="Other text")
    second_analysis = ArticleAnalysis(summary="Second summary", claims=["A claim"])

    repository.save(first, first_analysis)
    repository.save(second, second_analysis)
    restored = repository.load()

    assert restored == {
        "article-1": (first, first_analysis),
        "article-2": (second, second_analysis),
    }
    assert list(tmp_path.glob("*.tmp")) == []


def test_analysis_repository_missing_file_is_empty(tmp_path):
    assert AnalysisRepository(tmp_path / "not-created.json").load() == {}


def test_join_article_chunks_removes_configured_overlap():
    chunks = [(1, "three four five"), (0, "one two three four")]
    assert join_article_chunks(chunks, overlap=2) == "one two three four five"


def test_store_reconstructs_articles_from_existing_chunks_without_writing():
    class ReadOnlyCollection:
        def __init__(self):
            self.get_calls = []

        def get(self, include):
            self.get_calls.append(include)
            return {
                "documents": ["three four five", "one two three four"],
                "metadatas": [
                    {"article_id": "article-1", "title": "Report", "chunk_index": 1},
                    {"article_id": "article-1", "title": "Report", "chunk_index": 0},
                ],
            }

    store = object.__new__(ArticleStore)
    store.collection = ReadOnlyCollection()

    articles = store.articles_with_text(overlap=2)

    assert len(articles) == 1
    assert articles[0].id == "article-1"
    assert articles[0].text == "one two three four five"
    assert store.collection.get_calls == [["documents", "metadatas"]]
