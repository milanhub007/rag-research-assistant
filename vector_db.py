# vector_db.py
#
# What this file does:
#   Wraps all Qdrant interactions into a single class: QdrantStorage.
#   Every other file that needs to talk to Qdrant imports this class.
#   Nothing else in the project touches Qdrant directly.
#
#   QdrantStorage has two methods: upsert() and search()
# Before running:
#   docker run -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from custom_types import SearchResult, Paper
from data_loader import EMBED_DIM

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION = "papers"


class QdrantStorage:
    """
        Handles all reads and writes to the Qdrant vector database.
        Instantiate this class anywhere you need to store or search papers.

        Usage:
            store = QdrantStorage()
            store.upsert(ids, vectors, payloads)
            result = store.search(query_vector, top_k=5)
        """

    def __init__(self):
        self._client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        self._ensure_collection()

    def _ensure_collection(self):
        """
                Create the collection if it doesn't exist yet.
                Unlike recreate_collection(), this is safe to call multiple times —
                it will never wipe existing data.
                """
        existing = [c.name for c in self._client.get_collections().collections]
        if COLLECTION not in existing:
            self._client.create_collection(
                collection_name=COLLECTION,
                vectors_config=VectorParams(
                    size=EMBED_DIM,  # 384 — imported from data_loader.py
                    distance=Distance.COSINE,  # cosine similarity for text vectors
                ),
            )
            print(f"Created Qdrant collection '{COLLECTION}'")

        # ─────────────────────────────────────────
        # UPSERT — store papers in Qdrant
        # ─────────────────────────────────────────
        #   ids      — unique string ID per paper (e.g. "arxiv:2301.07041")
        #   vectors  — list of embedding vectors, one per paper
        #   payloads — list of metadata dicts, one per paper
        #
        # "Upsert" means insert or update — safe to call multiple times
        # with the same IDs. Duplicate papers won't be stored twice.

    def upsert(
            self,
            ids: list[str],
            vectors: list[list[float]],
            payloads: list[dict],
    ) -> int:
        """
            Store a batch of paper vectors and their metadata in Qdrant.
            Returns the number of papers stored.
            """
        # Qdrant requires integer IDs internally.
        # We hash each string ID to a stable integer.
        points = [
            PointStruct(
                id=abs(hash(ids[i])) % (2 ** 63),  # stable integer from string ID
                vector=vectors[i],
                payload={
                    **payloads[i],
                    "_string_id": ids[i],  # preserve the original string ID
                },
            )
            for i in range(len(ids))
        ]

        # Upsert in batches of 100 to avoid memory issues with large ingests
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i: i + batch_size]
            self._client.upsert(collection_name=COLLECTION, points=batch)

        return len(points)

        # ─────────────────────────────────────────
        # SEARCH — find relevant papers
        # ─────────────────────────────────────────
        #   query_vector — the embedded question
        #   top_k        — how many papers to return
        #
        # Returns a SearchResult (defined in custom_types.py) containing:
        #   papers   — full Paper objects
        #   contexts — abstracts formatted for the LLM prompt
        #   sources  — paper titles shown to the user as citations

    def search(
            self,
            query_vector: list[float],
            top_k: int = 5,
    ) -> SearchResult:
        """
        Search Qdrant for the most relevant papers to a query vector.
        Returns a SearchResult with papers, contexts, and sources.
        """
        response = self._client.query_points(
            collection_name=COLLECTION,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )

        papers = []
        contexts = []
        sources = []

        for r in response.points:
            p = r.payload

            paper = Paper(
                id=p.get("_string_id", ""),
                title=p.get("title", ""),
                abstract=p.get("abstract", ""),
                year=p.get("year"),
                authors=p.get("authors", []),
                source=p.get("source", "arxiv"),
            )
            papers.append(paper)

            # Context block sent to Claude — title + abstract
            contexts.append(
                f"Title: {paper.title} ({paper.year})\n"
                f"Abstract: {paper.abstract}"
            )

            # Source citation shown to the user
            authors_str = ", ".join(paper.authors[:2])
            if len(paper.authors) > 2:
                authors_str += " et al."
            sources.append(f"{paper.title} — {authors_str} ({paper.year})")

        return SearchResult(
            papers=papers,
            contexts=contexts,
            sources=sources,
        )

    def count(self) -> int:
        """Return the total number of papers stored in the collection."""
        return self._client.count(collection_name=COLLECTION).count