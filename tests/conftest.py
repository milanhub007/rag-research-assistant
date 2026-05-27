# Shared pytest fixtures used across all test files.
# pytest automatically loads this file before running any tests.
# Fixtures defined here are available to every test without importing.
#
# What is a fixture?
#   A fixture is a function that sets up something a test needs.
#   Instead of repeating setup code in every test, you define it
#   once here and inject it by name into your test functions.
#
# Place this file in your project root (same level as main.py).

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch


# ─────────────────────────────────────────────
# FIXTURE — FastAPI test client
# ─────────────────────────────────────────────
# TestClient lets you make HTTP requests to your
# FastAPI app without running a real server.
# Much faster than spinning up uvicorn for tests.

@pytest.fixture
def client():
    """
    Returns a FastAPI TestClient for your app.
    Mocks out QdrantStorage and embed_texts so tests
    don't need a real Qdrant instance running.
    """
    # We mock the heavy dependencies so tests run fast
    # and don't need Docker/Qdrant to be running
    with patch("main.QdrantStorage") as mock_qdrant, \
         patch("main.embed_texts") as mock_embed, \
         patch("main.ask_claude") as mock_claude:

        # embed_texts returns a fake 384-dim vector
        mock_embed.return_value = [[0.1] * 384]

        # QdrantStorage.search returns a fake SearchResult
        from custom_types import SearchResult, Paper
        mock_qdrant.return_value.search.return_value = SearchResult(
            papers=[
                Paper(
                    id="arxiv:1234",
                    title="Test Paper on LLMs",
                    abstract="This paper explores large language models.",
                    year=2024,
                    authors=["Alice Smith", "Bob Jones"],
                    source="arxiv",
                )
            ],
            contexts=["Title: Test Paper on LLMs (2024)\nAbstract: This paper explores large language models."],
            sources=["Test Paper on LLMs — Alice Smith, Bob Jones (2024)"],
        )

        # QdrantStorage.count returns a fake paper count
        mock_qdrant.return_value.count.return_value = 50

        # ask_claude returns a fake answer
        mock_claude.return_value = "This is a test answer about large language models."

        from main import app
        yield TestClient(app)


# ─────────────────────────────────────────────
# FIXTURE — sample Paper object
# ─────────────────────────────────────────────

@pytest.fixture
def sample_paper():
    """Returns a valid Paper object for use in tests."""
    from custom_types import Paper
    return Paper(
        id       = "arxiv:2301.07041",
        title    = "Attention Is All You Need",
        abstract = "The dominant sequence transduction models are based on complex recurrent neural networks.",
        year     = 2017,
        authors  = ["Ashish Vaswani", "Noam Shazeer"],
        source   = "arxiv",
    )


# ─────────────────────────────────────────────
# FIXTURE — sample papers list
# ─────────────────────────────────────────────

@pytest.fixture
def sample_papers():
    """Returns a list of valid Paper objects for bulk tests."""
    from custom_types import Paper
    return [
        Paper(
            id       = f"arxiv:000{i}",
            title    = f"Test Paper {i}",
            abstract = f"Abstract for test paper number {i} about AI research.",
            year     = 2020 + i,
            authors  = [f"Author {i}"],
            source   = "arxiv",
        )
        for i in range(5)
    ]