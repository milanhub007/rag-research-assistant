# Tests for vector_db.py — QdrantStorage class
#
# These tests MOCK Qdrant — they do not need Docker running.
# We test the logic of QdrantStorage, not Qdrant itself.
#
# What we're testing:
#   - _ensure_collection() creates collection when missing
#   - _ensure_collection() skips creation when already exists
#   - upsert() calls Qdrant with correct number of points
#   - upsert() handles batching correctly
#   - search() returns a correctly shaped SearchResult
#   - count() returns the paper count

from unittest.mock import MagicMock, patch
from custom_types import SearchResult


# ─────────────────────────────────────────────
# Helper — build a mock qdrant search result
# ─────────────────────────────────────────────

def make_mock_search_result(title="Test Paper", year=2023):
    """Create a fake Qdrant search result object."""
    mock_result = MagicMock()
    mock_result.score = 0.87
    mock_result.payload = {
        "_string_id": "arxiv:001",
        "title": title,
        "abstract": "A test abstract about large language models.",
        "year": year,
        "authors": ["Alice Smith", "Bob Jones"],
        "source": "arxiv",
    }
    return mock_result


# ─────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────

class TestQdrantStorage:

    @patch("vector_db.QdrantClient")
    def test_creates_collection_when_missing(self, mock_client_class):
        """_ensure_collection should create collection if it doesn't exist."""
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client

        # Simulate collection not existing
        mock_client.get_collections.return_value.collections = []

        from vector_db import QdrantStorage
        store = QdrantStorage()

        # create_collection should have been called once
        mock_client.create_collection.assert_called_once()

    @patch("vector_db.QdrantClient")
    def test_skips_creation_when_collection_exists(self, mock_client_class):
        """_ensure_collection should not recreate an existing collection."""
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client

        # Simulate collection already existing
        existing = MagicMock()
        existing.name = "papers"
        mock_client.get_collections.return_value.collections = [existing]

        from vector_db import QdrantStorage
        store = QdrantStorage()

        # create_collection should NOT have been called
        mock_client.create_collection.assert_not_called()

    @patch("vector_db.QdrantClient")
    def test_upsert_returns_correct_count(self, mock_client_class):
        """upsert() should return the number of papers stored."""
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.get_collections.return_value.collections = []

        from vector_db import QdrantStorage
        store = QdrantStorage()

        ids = ["arxiv:001", "arxiv:002", "arxiv:003"]
        vectors = [[0.1] * 384] * 3
        payloads = [{"title": f"Paper {i}", "abstract": f"Abstract {i}",
                     "year": 2023, "authors": [], "source": "arxiv"}
                    for i in range(3)]

        count = store.upsert(ids, vectors, payloads)
        assert count == 3

    @patch("vector_db.QdrantClient")
    def test_upsert_batches_correctly(self, mock_client_class):
        """upsert() should call Qdrant.upsert() in batches of 100."""
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.get_collections.return_value.collections = []

        from vector_db import QdrantStorage
        store = QdrantStorage()

        # 250 papers — should result in 3 batches (100 + 100 + 50)
        n = 250
        ids = [f"arxiv:{i:03d}" for i in range(n)]
        vectors = [[0.1] * 384] * n
        payloads = [{"title": f"Paper {i}", "abstract": f"Abstract {i}",
                     "year": 2023, "authors": [], "source": "arxiv"}
                    for i in range(n)]

        store.upsert(ids, vectors, payloads)

        # Should have been called 3 times
        assert mock_client.upsert.call_count == 3

    @patch("vector_db.QdrantClient")
    def test_search_returns_search_result(self, mock_client_class):
        """search() should return a SearchResult with correct structure."""
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.get_collections.return_value.collections = []

        # Mock Qdrant search response
        mock_client.search.return_value = [
            make_mock_search_result("Paper A", 2023),
            make_mock_search_result("Paper B", 2022),
        ]

        from vector_db import QdrantStorage
        store = QdrantStorage()
        result = store.search(query_vector=[0.1] * 384, top_k=2)

        assert isinstance(result, SearchResult)
        assert len(result.papers) == 2
        assert len(result.contexts) == 2
        assert len(result.sources) == 2

    @patch("vector_db.QdrantClient")
    def test_search_paper_fields(self, mock_client_class):
        """search() should correctly populate Paper fields from payload."""
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.get_collections.return_value.collections = []
        mock_client.search.return_value = [
            make_mock_search_result("Attention Is All You Need", 2017)
        ]

        from vector_db import QdrantStorage
        store = QdrantStorage()
        result = store.search(query_vector=[0.1] * 384, top_k=1)

        paper = result.papers[0]
        assert paper.title == "Attention Is All You Need"
        assert paper.year == 2017

    @patch("vector_db.QdrantClient")
    def test_count_returns_integer(self, mock_client_class):
        """count() should return the number of papers as an integer."""
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.get_collections.return_value.collections = []
        mock_client.count.return_value.count = 42

        from vector_db import QdrantStorage
        store = QdrantStorage()
        assert store.count() == 42

    @patch("vector_db.QdrantClient")
    def test_search_empty_results(self, mock_client_class):
        """search() with no matching papers should return empty SearchResult."""
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.get_collections.return_value.collections = []
        mock_client.search.return_value = []

        from vector_db import QdrantStorage
        store = QdrantStorage()
        result = store.search(query_vector=[0.1] * 384, top_k=5)

        assert result.papers == []
        assert result.contexts == []
        assert result.sources == []
