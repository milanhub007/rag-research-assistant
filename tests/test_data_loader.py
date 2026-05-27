# Tests for data_loader.py
#
# What we're testing:
#   - embed_texts() returns correct shape
#   - embed_texts() handles single and multiple texts
#   - load_papers_from_file() reads and validates correctly
#   - load_papers_from_file() raises on missing file
#
# embed_texts() calls fastembed which runs locally —
# no API key needed. These tests are safe to run anytime.
# ArXiv fetch tests are mocked — no real network calls.

import json
import pytest
from data_loader import embed_texts, load_papers_from_file, EMBED_DIM
from custom_types import Paper


# ─────────────────────────────────────────────
# embed_texts()
# ─────────────────────────────────────────────

class TestEmbedTexts:

    def test_returns_list(self):
        """embed_texts should return a list."""
        result = embed_texts(["hello world"])
        assert isinstance(result, list)

    def test_one_vector_per_text(self):
        """Should return exactly one vector per input text."""
        texts  = ["first text", "second text", "third text"]
        result = embed_texts(texts)
        assert len(result) == len(texts)

    def test_vector_is_correct_dimension(self):
        """Each vector should have EMBED_DIM (384) dimensions."""
        result = embed_texts(["test sentence about AI"])
        assert len(result[0]) == EMBED_DIM

    def test_vector_contains_floats(self):
        """Each vector element should be a float."""
        result = embed_texts(["test sentence"])
        assert all(isinstance(v, float) for v in result[0])

    def test_single_text(self):
        """Should handle a single text without errors."""
        result = embed_texts(["single input"])
        assert len(result) == 1
        assert len(result[0]) == EMBED_DIM

    def test_similar_texts_similar_vectors(self):
        """
        Two semantically similar texts should produce vectors
        that are closer to each other than to a very different text.
        This is a basic sanity check on embedding quality.
        """
        import numpy as np

        texts = [
            "large language models and transformers",
            "LLMs and transformer architecture",   # similar to above
            "cooking recipes and kitchen tools",   # very different
        ]
        vectors = embed_texts(texts)

        v1 = np.array(vectors[0])
        v2 = np.array(vectors[1])
        v3 = np.array(vectors[2])

        # Cosine similarity
        def cosine_sim(a, b):
            return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

        sim_similar  = cosine_sim(v1, v2)
        sim_different = cosine_sim(v1, v3)

        # Similar texts should be more similar than different texts
        assert sim_similar > sim_different, (
            f"Expected similar texts to be closer: "
            f"similar={sim_similar:.3f}, different={sim_different:.3f}"
        )

    def test_empty_list(self):
        """embed_texts with empty list should return empty list."""
        result = embed_texts([])
        assert result == []


# ─────────────────────────────────────────────
# load_papers_from_file()
# ─────────────────────────────────────────────

class TestLoadPapersFromFile:

    def test_loads_valid_papers(self, tmp_path):
        """Should load and validate papers from a JSON file."""
        papers_data = [
            {
                "id":       "arxiv:001",
                "title":    "Test Paper",
                "abstract": "Test abstract about AI.",
                "year":     2023,
                "authors":  ["Alice"],
                "source":   "arxiv",
            }
        ]
        # Write to a temp file
        file_path = tmp_path / "papers.json"
        file_path.write_text(json.dumps(papers_data))

        papers = load_papers_from_file(str(file_path))

        assert len(papers) == 1
        assert isinstance(papers[0], Paper)
        assert papers[0].title == "Test Paper"

    def test_loads_multiple_papers(self, tmp_path):
        """Should load all papers from the file."""
        papers_data = [
            {"id": f"arxiv:00{i}", "title": f"Paper {i}",
             "abstract": f"Abstract {i}", "source": "arxiv"}
            for i in range(10)
        ]
        file_path = tmp_path / "papers.json"
        file_path.write_text(json.dumps(papers_data))

        papers = load_papers_from_file(str(file_path))
        assert len(papers) == 10

    def test_raises_on_missing_file(self):
        """Should raise FileNotFoundError if file does not exist."""
        with pytest.raises(FileNotFoundError):
            load_papers_from_file("nonexistent_file.json")

    def test_handles_missing_optional_fields(self, tmp_path):
        """Papers without year or authors should still load — they're optional."""
        papers_data = [
            {
                "id":       "arxiv:001",
                "title":    "Minimal Paper",
                "abstract": "Just the required fields.",
                "source":   "arxiv",
                # year and authors omitted — should use defaults
            }
        ]
        file_path = tmp_path / "papers.json"
        file_path.write_text(json.dumps(papers_data))

        papers = load_papers_from_file(str(file_path))
        assert papers[0].year    is None
        assert papers[0].authors == []