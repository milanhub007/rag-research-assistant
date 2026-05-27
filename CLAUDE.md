# CLAUDE.md

## Project
AI Co-scientist — RAG pipeline answering AI research questions from ArXiv papers via Claude.

## Running locally (4 processes)
```bash
docker run -p 6333:6333 -v ${PWD}/qdrant_storage:/qdrant/storage qdrant/qdrant
uvicorn main:app --reload --port 8000
npx --ignore-scripts=false inngest-cli@latest dev -u http://localhost:8000/api/inngest
streamlit run streamlit_app.py
```

## Running tests
```bash
pytest tests/
```

## File map
| File               | Responsibility                                                               |
|--------------------|------------------------------------------------------------------------------|
| `main.py`          | FastAPI app + 3 Inngest functions: ingest, query, daily eval cron            |
| `streamlit_app.py` | Streamlit UI — HTTP only, never imports project modules directly             |
| `data_loader.py`   | ArXiv fetch + fastembed embeddings                                           |
| `vector_db.py`     | All Qdrant I/O — single class `QdrantStorage` with `upsert()` and `search()` |
| `custom_types.py`  | All Pydantic models — single source of truth for data shapes                 |
| `evaluate.py`      | RAGAS evaluation — run standalone or via Inngest cron at 9am daily           |

## Hard constraints

**Embedding model** — `BAAI/bge-small-en-v1.5` produces 384-dim vectors. `EMBED_DIM` in `data_loader.py` and the Qdrant collection config must always match. Changing the model requires deleting and recreating the `papers` collection in Qdrant.

**Qdrant integer IDs** — Qdrant requires integer point IDs. String IDs like `arxiv:2301.07041` are hashed to stable integers via `abs(hash(id)) % (2**63)`. The original string ID is preserved in the `_string_id` payload field.

**ArXiv only** — Semantic Scholar was removed due to API errors. Paper source is always ArXiv, filtered to `cs.AI`, `cs.LG`, `cs.CL`.

**Inngest for background work** — ingest and gap detection run as Inngest steps for automatic retries. The `/query` HTTP endpoint runs the same pipeline synchronously for the Streamlit UI.

**Query log** — `query_log.jsonl` is the data source for RAGAS. Every call to `POST /query` appends `{timestamp, question, answer, contexts}`. Capped at 10,000 entries.

## Environment variables
```
ANTHROPIC_API_KEY=    # required — used by main.py and evaluate.py
INNGEST_DEV=1         # required — enables local Inngest dev mode
```

## Common changes

**Add an ArXiv category** → edit `ARXIV_CATEGORIES` list in `data_loader.py`

**Change embedding model** → update `EMBED_MODEL` and `EMBED_DIM` in `data_loader.py`, then delete the Qdrant `papers` collection so it is recreated with the right vector size

**Change Claude model** → update `model=` in `ask_claude()` in `main.py` and `ChatAnthropic(model=...)` in `evaluate.py`

**Change eval sample size** → update `SAMPLE_SIZE` in `evaluate.py`

**Adjust log cap** → update `MAX_LOG_ENTRIES` in `main.py`
