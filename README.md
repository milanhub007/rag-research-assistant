# AI Co-scientist

A Retrieval-Augmented Generation (RAG) system that answers questions about AI research. Ask anything about machine learning, NLP, or AI — it searches a local vector database of ArXiv papers and uses Claude to generate grounded, cited answers. It also detects unanswered research gaps in the retrieved literature.

## Architecture

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| API | FastAPI |
| Job orchestration | Inngest |
| Vector database | Qdrant (Docker) |
| Embeddings | fastembed — BAAI/bge-small-en-v1.5 (384-dim, local) |
| LLM | Claude claude-sonnet-4-5 (Anthropic) |
| Evaluation | RAGAS |

## Prerequisites

- Python 3.11+
- Docker
- Node.js (for Inngest CLI)
- Anthropic API key

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create .env in project root
ANTHROPIC_API_KEY=your_key_here
INNGEST_DEV=1
```

## Running

Four processes must run concurrently. Open four terminals:

```bash
# Terminal 1 — Qdrant
docker run -p 6333:6333 -v ${PWD}/qdrant_storage:/qdrant/storage qdrant/qdrant

# Terminal 2 — FastAPI backend
uvicorn main:app --reload --port 8000

# Terminal 3 — Inngest dev server
npx --ignore-scripts=false inngest-cli@latest dev -u http://localhost:8000/api/inngest

# Terminal 4 — Streamlit UI
streamlit run streamlit_app.py
```

Then open **http://localhost:8501** in your browser.

> **Tip:** Use [Honcho](https://honcho.readthedocs.io/) to start everything with one command.
> `pip install honcho` then `honcho start`

## Usage

1. **Ingest papers** — use the sidebar to fetch papers from ArXiv (first time only, ~500 papers takes a few minutes)
2. **Ask a question** — type any research question and click Ask
3. **Review gaps** — toggle "Detect research gaps" to get 3–5 unanswered questions from the literature

Monitor ingest pipeline progress at **http://localhost:8288** (Inngest dashboard).

## Project Structure

```
├── main.py              # FastAPI app + Inngest pipeline functions
├── streamlit_app.py     # Streamlit frontend (HTTP only, no direct imports)
├── data_loader.py       # ArXiv fetch + fastembed embeddings
├── vector_db.py         # Qdrant wrapper (QdrantStorage)
├── custom_types.py      # Pydantic models
├── evaluate.py          # RAGAS evaluation — run manually or via daily cron
├── tests/               # Test suite
├── requirements.txt
└── .env                 # API keys — not committed
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Backend status and paper count |
| `POST` | `/ingest` | Trigger ArXiv ingest (background job) |
| `POST` | `/query` | Ask a research question |
| `GET` | `/eval-history` | RAGAS score history |

Interactive docs: **http://localhost:8000/docs**

## Evaluation

RAGAS evaluation runs automatically every morning at 9am via Inngest cron, sampling 20 queries from `query_log.jsonl`. Run manually at any time:

```bash
python evaluate.py
```

Three metrics, each scored 0–1 (target ≥ 0.7):

- **Faithfulness** — is the answer grounded in the retrieved papers?
- **Answer Relevancy** — does the answer address the question?
- **Context Precision** — are the most relevant papers ranked first?

Score history is appended to `eval_history.jsonl` and available via `GET /eval-history`.

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `ANTHROPIC_API_KEY` | Yes | Anthropic API key |
| `INNGEST_DEV` | Yes | Set to `1` for local dev |
