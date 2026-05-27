# Tests for custom_types.py
#
# What we're testing:
#   - Pydantic models validate correct data
#   - Pydantic models reject invalid data
#   - Default values work correctly
#   - Optional fields handle None correctly
#
# These tests have NO external dependencies —
# no Qdrant, no ArXiv, no Claude needed.
# They run in milliseconds.

import pytest
from pydantic import ValidationError
from custom_types import (
    Paper,
    IngestResult,
    QueryResult,
    QueryRequest,
    IngestRequest,
)


# ─────────────────────────────────────────────
# Paper model
# ─────────────────────────────────────────────

class TestPaper:

    def test_valid_paper(self):
        """A fully populated paper should be created without errors."""
        paper = Paper(
            id="arxiv:2301.07041",
            title="Attention Is All You Need",
            abstract="The dominant sequence transduction models...",
            year=2017,
            authors=["Ashish Vaswani", "Noam Shazeer"],
            source="arxiv",
        )
        assert paper.id == "arxiv:2301.07041"
        assert paper.title == "Attention Is All You Need"
        assert paper.year == 2017
        assert len(paper.authors) == 2

    def test_paper_default_source(self):
        """Source should default to 'arxiv' if not provided."""
        paper = Paper(
            id="arxiv:001",
            title="Test",
            abstract="Test abstract",
        )
        assert paper.source == "arxiv"

    def test_paper_default_authors(self):
        """Authors should default to empty list if not provided."""
        paper = Paper(
            id="arxiv:001",
            title="Test",
            abstract="Test abstract",
        )
        assert paper.authors == []

    def test_paper_optional_year(self):
        """Year should be None if not provided — some ArXiv papers lack it."""
        paper = Paper(
            id="arxiv:001",
            title="Test",
            abstract="Test abstract",
        )
        assert paper.year is None

    def test_paper_missing_required_field(self):
        """Creating a paper without 'title' should raise a ValidationError."""
        with pytest.raises(ValidationError):
            Paper(
                id="arxiv:001",
                abstract="Test abstract",
                # title is missing — should fail
            )

    def test_paper_missing_id(self):
        """Creating a paper without 'id' should raise a ValidationError."""
        with pytest.raises(ValidationError):
            Paper(
                title="Test",
                abstract="Test abstract",
                # id is missing — should fail
            )

    def test_paper_serialisation(self):
        """model_dump() should return a plain dict with all fields."""
        paper = Paper(
            id="arxiv:001",
            title="Test",
            abstract="Abstract",
            year=2023,
            authors=["Alice"],
            source="arxiv",
        )
        d = paper.model_dump()
        assert isinstance(d, dict)
        assert d["id"] == "arxiv:001"
        assert d["title"] == "Test"
        assert d["year"] == 2023


# ─────────────────────────────────────────────
# IngestResult model
# ─────────────────────────────────────────────

class TestIngestResult:

    def test_valid_ingest_result(self):
        result = IngestResult(ingested=100, skipped=5)
        assert result.ingested == 100
        assert result.skipped == 5

    def test_skipped_defaults_to_zero(self):
        """skipped should default to 0 if not provided."""
        result = IngestResult(ingested=50)
        assert result.skipped == 0

    def test_missing_ingested_raises(self):
        with pytest.raises(ValidationError):
            IngestResult()  # ingested is required


# ─────────────────────────────────────────────
# QueryResult model
# ─────────────────────────────────────────────

class TestQueryResult:

    def test_valid_query_result(self):
        result = QueryResult(
            answer="LLMs learn through RLHF.",
            sources=["Paper A", "Paper B"],
            num_contexts=2,
            gaps=["What about long context?"],
        )
        assert result.answer == "LLMs learn through RLHF."
        assert result.num_contexts == 2
        assert len(result.gaps) == 1

    def test_gaps_defaults_to_empty_list(self):
        """gaps should default to [] when detect_gaps=False."""
        result = QueryResult(
            answer="Some answer.",
            sources=[],
            num_contexts=0,
        )
        assert result.gaps == []


# ─────────────────────────────────────────────
# QueryRequest model
# ─────────────────────────────────────────────

class TestQueryRequest:

    def test_valid_query_request(self):
        req = QueryRequest(question="What is RLHF?")
        assert req.question == "What is RLHF?"
        assert req.top_k == 5  # default
        assert req.detect_gaps is True  # default

    def test_custom_top_k(self):
        req = QueryRequest(question="Test?", top_k=10)
        assert req.top_k == 10

    def test_missing_question_raises(self):
        with pytest.raises(ValidationError):
            QueryRequest()  # question is required


# ─────────────────────────────────────────────
# IngestRequest model
# ─────────────────────────────────────────────

class TestIngestRequest:

    def test_default_values(self):
        """Both fields have defaults — creating with no args should work."""
        req = IngestRequest()
        assert req.query == "large language model AI"
        assert req.max_results == 500

    def test_custom_values(self):
        req = IngestRequest(query="transformer architecture", max_results=100)
        assert req.query == "transformer architecture"
        assert req.max_results == 100
