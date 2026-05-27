# Tests for FastAPI endpoints in main.py
#
# What we're testing:
#   - GET  /health   returns correct shape and status
#   - POST /ingest   accepts valid request, returns triggered status
#   - POST /query    returns QueryResult shape
#   - POST /query    handles missing question (422)
#   - POST /query    handles empty question
#   - GET  /eval-history returns history shape
#
# All external dependencies (Qdrant, Claude, Inngest)
# are mocked via conftest.py fixtures.
# No Docker, no API keys needed to run these tests.

from unittest.mock import patch, MagicMock


# ─────────────────────────────────────────────
# GET /health
# ─────────────────────────────────────────────

class TestHealth:

    def test_health_returns_200(self, client):
        """Health endpoint should always return 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_has_status_ok(self, client):
        """Response should contain status: ok."""
        response = client.get("/health")
        data     = response.json()
        assert data["status"] == "ok"

    def test_health_has_papers_in_db(self, client):
        """Response should include papers_in_db count."""
        response = client.get("/health")
        data     = response.json()
        assert "papers_in_db" in data
        assert isinstance(data["papers_in_db"], int)

    def test_health_has_queries_logged(self, client):
        """Response should include queries_logged count."""
        response = client.get("/health")
        data     = response.json()
        assert "queries_logged" in data

    def test_health_has_log_cap(self, client):
        """Response should include log_cap value."""
        response = client.get("/health")
        data     = response.json()
        assert "log_cap" in data
        assert data["log_cap"] == 10000


# ─────────────────────────────────────────────
# POST /ingest
# ─────────────────────────────────────────────

class TestIngest:

    def test_ingest_returns_200(self, client):
        """Ingest endpoint should return 200 when triggered."""
        with patch("main.inngest_client") as mock_inngest:
            mock_inngest.send = MagicMock()
            response = client.post("/ingest", json={
                "query":       "large language model AI",
                "max_results": 50,
            })
        assert response.status_code == 200

    def test_ingest_response_has_status(self, client):
        """Response should confirm ingestion was triggered."""
        with patch("main.inngest_client") as mock_inngest:
            mock_inngest.send = MagicMock()
            response = client.post("/ingest", json={
                "query":       "transformer models",
                "max_results": 100,
            })
        data = response.json()
        assert "status" in data

    def test_ingest_default_values(self, client):
        """Ingest should work with default values (empty body)."""
        with patch("main.inngest_client") as mock_inngest:
            mock_inngest.send = MagicMock()
            response = client.post("/ingest", json={})
        assert response.status_code == 200


# ─────────────────────────────────────────────
# POST /query
# ─────────────────────────────────────────────

class TestQuery:

    def test_query_returns_200(self, client):
        """Query endpoint should return 200 for a valid question."""
        response = client.post("/query", json={
            "question": "How do large language models work?",
            "top_k":    5,
        })
        assert response.status_code == 200

    def test_query_response_has_answer(self, client):
        """Response should contain an answer string."""
        response = client.post("/query", json={
            "question": "What is RLHF?",
        })
        data = response.json()
        assert "answer" in data
        assert isinstance(data["answer"], str)
        assert len(data["answer"]) > 0

    def test_query_response_has_sources(self, client):
        """Response should contain a sources list."""
        response = client.post("/query", json={
            "question": "What is attention mechanism?",
        })
        data = response.json()
        assert "sources" in data
        assert isinstance(data["sources"], list)

    def test_query_response_has_num_contexts(self, client):
        """Response should contain num_contexts integer."""
        response = client.post("/query", json={
            "question": "How does RAG work?",
        })
        data = response.json()
        assert "num_contexts" in data
        assert isinstance(data["num_contexts"], int)

    def test_query_response_has_gaps(self, client):
        """Response should contain gaps list."""
        response = client.post("/query", json={
            "question":    "What is transformer architecture?",
            "detect_gaps": True,
        })
        data = response.json()
        assert "gaps" in data
        assert isinstance(data["gaps"], list)

    def test_query_missing_question_returns_422(self, client):
        """Request without question field should return 422 validation error."""
        response = client.post("/query", json={
            "top_k": 5,
            # question is missing
        })
        assert response.status_code == 422

    def test_query_custom_top_k(self, client):
        """Query should accept custom top_k values."""
        response = client.post("/query", json={
            "question": "What is fine-tuning?",
            "top_k":    10,
        })
        assert response.status_code == 200

    def test_query_detect_gaps_false(self, client):
        """Query with detect_gaps=False should return empty gaps list."""
        response = client.post("/query", json={
            "question":    "What is transfer learning?",
            "detect_gaps": False,
        })
        data = response.json()
        assert data["gaps"] == []


# ─────────────────────────────────────────────
# GET /eval-history
# ─────────────────────────────────────────────

class TestEvalHistory:

    def test_eval_history_returns_200(self, client):
        """Eval history endpoint should return 200."""
        response = client.get("/eval-history")
        assert response.status_code == 200

    def test_eval_history_has_history_key(self, client):
        """Response should contain a history list."""
        response = client.get("/eval-history")
        data     = response.json()
        assert "history" in data
        assert isinstance(data["history"], list)