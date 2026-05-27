# What this file does:
#     1. fetch_papers() / load_papers_from_file() — get paper data
#     2. embed_texts()                            — turn text into vectors
#
# Key decisions locked in for this project:
#   - ArXiv only (Semantic Scholar was erroring)
#   - fastembed for embeddings (no PyTorch/protobuf conflicts on Python 3.11)
#   - BAAI/bge-small-en-v1.5 model — 384-dim vectors, free, runs locally
#   pip install arxiv fastembed

import json
import arxiv
from fastembed import TextEmbedding
from custom_types import Paper

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
# EMBED_MODEL and EMBED_DIM must stay in sync.
# If you change the model, update EMBED_DIM to
# match and recreate your Qdrant collection.

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384

ARXIV_CATEGORIES = ["cs.AI", "cs.LG", "cs.CL"]
# cs.AI = Artificial Intelligence
# cs.LG = Machine Learning
# cs.CL = Computation and Language (NLP)


# ─────────────────────────────────────────────
# EMBEDDING MODEL — loaded once at import time
# ─────────────────────────────────────────────
# Loading the model is slow (~2 seconds).
# By doing it here at module level, it loads
# once when main.py starts — not on every call
# to embed_texts(). This is the same pattern
# First run: downloads model (~130MB), cached after.

print("Loading fastembed model (downloads once ~130MB on first run)...")
_embedding_model = TextEmbedding(EMBED_MODEL)
print("Embedding model ready.")


# ─────────────────────────────────────────────
# FETCH — get papers from ArXiv
# ─────────────────────────────────────────────
# Mirrors Tim's load_and_chunk_pdf():
#   His:  path → list[str]    (text chunks from PDF)
#   Ours: query → list[Paper] (structured papers from ArXiv)

def fetch_papers(
        query: str,
        max_results: int = 500,
        categories: list[str] = ARXIV_CATEGORIES,
        save_to: str = None,
) -> list[Paper]:
    """
    Fetch papers from ArXiv for a given search query.
    Returns a list of Paper objects.

    Args:
        query:       Search query, e.g. "large language model AI"
        max_results: Maximum number of papers to fetch
        categories:  ArXiv category filters — keeps results on topic
        save_to:     Optional file path to save raw JSON (e.g. "papers.json")
                     Use this to avoid re-fetching on every run.
    """
    cat_filter = " OR ".join(f"cat:{c}" for c in categories)
    full_query = f"({query}) AND ({cat_filter})"

    search = arxiv.Search(
        query=full_query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    client = arxiv.Client()
    papers = []
    raw = []

    print(f"Fetching up to {max_results} papers for: '{query}'")

    for result in client.results(search):
        abstract = (result.summary or "").strip()
        if not abstract:
            continue  # skip papers with nothing to embed

        arxiv_id = result.get_short_id().split("v")[0]
        author_names = [a.name for a in result.authors]
        year = result.published.year if result.published else None

        paper = Paper(
            id=f"arxiv:{arxiv_id}",
            title=result.title or "",
            abstract=abstract,
            year=year,
            authors=author_names,
            source="arxiv",
        )
        papers.append(paper)
        raw.append(paper.model_dump())

        if len(papers) % 100 == 0:
            print(f"  Fetched {len(papers)} papers...")

    print(f"Fetched {len(papers)} papers total.")

    if save_to:
        with open(save_to, "w", encoding="utf-8") as f:
            json.dump(raw, f, indent=2, ensure_ascii=False)
        print(f"Saved to {save_to}")

    return papers


# ─────────────────────────────────────────────
# LOAD FROM FILE — skip re-fetching ArXiv
# ─────────────────────────────────────────────
# Once you have papers.json, use this instead
# of fetch_papers() to avoid hitting ArXiv again.

def load_papers_from_file(path: str = "papers.json") -> list[Paper]:
    """
    Load previously fetched papers from a JSON file.
    Returns a list of Paper objects validated by Pydantic.
    Raises FileNotFoundError if the file doesn't exist yet —
    run fetch_papers.py first.
    """
    print(f"Loading papers from {path}...")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Pydantic validates every field — raises a clear error
    # if the file is malformed or missing expected fields
    papers = [Paper(**p) for p in raw]
    print(f"Loaded {len(papers)} papers.")
    return papers


# ─────────────────────────────────────────────
# EMBED — convert text to vectors
# ─────────────────────────────────────────────
# list[str] → list[list[float]]  using fastembed locally

def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Convert a list of strings into embedding vectors.
    Returns one vector (list of 384 floats) per input text.

    Uses fastembed — runs locally, no API key, no cost.
    """
    embeddings = list(_embedding_model.embed(texts))
    return [vec.tolist() for vec in embeddings]

