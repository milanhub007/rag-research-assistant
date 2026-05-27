# What this file does:
#   FastAPI app + Inngest functions that power the entire project.
#
#   Two Inngest functions:
#     1. rag/ingest_papers — fetches from ArXiv and loads into Qdrant
#     2. rag/query_papers  — answers a question + detects research gaps
#
# How to run (4 terminals):
#   Terminal 1: docker run -p 6333:6333 -v ${PWD}/qdrant_storage:/qdrant/storage qdrant/qdrant
#   Terminal 2: uvicorn main:app --reload --port 8000
#   Terminal 3: npx --ignore-scripts=false inngest-cli@latest dev -u http://localhost:8000/api/inngest
#   Terminal 4: streamlit run streamlit_app.py
#
# Inngest dashboard: http://localhost:8288
# .env must contain: ANTHROPIC_API_KEY and INNGEST_DEV=1


import logging
import asyncio
import json
import subprocess
import datetime
from datetime import datetime as dt

from fastapi import FastAPI
import inngest
import inngest.fast_api
from dotenv import load_dotenv
from anthropic import Anthropic

from data_loader import fetch_papers, embed_texts, ARXIV_CATEGORIES
from vector_db import QdrantStorage
from custom_types import (
    IngestResult,
    SearchResult,
    QueryResult,
    QueryRequest,
    IngestRequest,
)

load_dotenv()

anthropic_client = Anthropic()

# ─────────────────────────────────────────────
# LOG FILE PATHS
# ─────────────────────────────────────────────
# query_log.jsonl   — every user query logged here
# eval_history.jsonl — RAGAS scores appended after each eval run

QUERY_LOG_FILE = "query_log.jsonl"
EVAL_LOG_FILE = "eval_history.jsonl"

# ─────────────────────────────────────────────
# INNGEST CLIENT
# ─────────────────────────────────────────────
inngest_client = inngest.Inngest(
    app_id="ai_coscientist",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)


# ─────────────────────────────────────────────
# HELPER — ask Claude
# ─────────────────────────────────────────────

def ask_claude(system: str, user: str, max_tokens: int = 1024) -> str:
    response = anthropic_client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=max_tokens,
        messages=[
            {"role": "user", "content": f"{system}\n\n{user}"}
        ],
    )
    return response.content[0].text.strip()


# ─────────────────────────────────────────────
# HELPER — async query logger
# ─────────────────────────────────────────────
# Writes every query to query_log.jsonl in the
# background without blocking the API response.
# This is the data source for RAGAS evaluation.

# Maximum number of queries to keep in the log file.
# When this limit is hit, the oldest entries are dropped
# and only the most recent MAX_LOG_ENTRIES are kept.
# This prevents the file from growing indefinitely.

MAX_LOG_ENTRIES = 10_000


async def log_query(
        question: str,
        answer: str,
        contexts: list[str],
):
    """
    Append a query entry to query_log.jsonl asynchronously.
    Runs in a background thread so it never slows down the response.
    Each line is a self-contained JSON object (JSONL format).
    Automatically trims the file to the last MAX_LOG_ENTRIES entries.
    """
    entry = {
        "timestamp": dt.utcnow().isoformat(),
        "question": question,
        "answer": answer,
        "contexts": contexts,
    }

    def _write():
        # Read existing lines
        try:
            with open(QUERY_LOG_FILE, "r", encoding="utf-8") as f:
                lines = f.readlines()
        except FileNotFoundError:
            lines = []

        # Append the new entry
        lines.append(json.dumps(entry) + "\n")

        # Trim to last MAX_LOG_ENTRIES — drop oldest if over the limit
        if len(lines) > MAX_LOG_ENTRIES:
            lines = lines[-MAX_LOG_ENTRIES:]

        # Write the trimmed log back
        with open(QUERY_LOG_FILE, "w", encoding="utf-8") as f:
            f.writelines(lines)

    # asyncio.to_thread runs the blocking file write
    # in a separate thread — does not block the event loop
    await asyncio.to_thread(_write)


# FUNCTION 1 — Ingest papers
# ─────────────────────────────────────────────
# Triggered by: POST /ingest from Streamlit sidebar
# Steps:
#   1. fetch  — pull papers from ArXiv via data_loader.fetch_papers()
#   2. embed  — convert abstracts to vectors via data_loader.embed_texts()
#   3. upsert — store in Qdrant via QdrantStorage.upsert()
#
# Throttle: max 2 runs per minute (respects ArXiv rate limits)
# Rate limit: 1 ingest per hour per query (stops accidental re-ingestion)

@inngest_client.create_function(
    fn_id="RAG: Ingest Papers",
    trigger=inngest.TriggerEvent(event="rag/ingest_papers"),
    throttle=inngest.Throttle(
        limit=2,
        period=datetime.timedelta(minutes=1),
    ),
    rate_limit=inngest.RateLimit(
        limit=1,
        period=datetime.timedelta(hours=1),
        key="event.data.query",
    ),
)
async def rag_ingest_papers(ctx: inngest.Context):
    query = ctx.event.data.get("query", "large language model AI")
    max_results = int(ctx.event.data.get("max_results", 500))

    # ── Step 1: Fetch papers from ArXiv ──
    # data_loader.fetch_papers() handles all ArXiv API calls.
    # If this step fails (e.g. network error), Inngest retries only here.
    def _fetch(_ctx):
        papers = fetch_papers(
            query=query,
            max_results=max_results,
            categories=ARXIV_CATEGORIES,
        )
        return {
            "count": len(papers),
            "papers": [p.model_dump() for p in papers],
        }

    fetched = await ctx.step.run("fetch-from-arxiv", lambda: _fetch(ctx))
    papers_data = fetched["papers"]
    ctx.logger.info(f"Fetched {len(papers_data)} papers for query: '{query}'")

    # ── Step 2: Embed abstracts ──
    # fastembed runs locally — no API calls, no rate limits here.
    def _embed(_ctx):
        texts = [p["abstract"] for p in papers_data if p.get("abstract")]
        vecs = embed_texts(texts)
        return {"vectors": vecs, "count": len(vecs)}

    embedded = await ctx.step.run("embed-abstracts", lambda: _embed(ctx))
    vectors = embedded["vectors"]
    ctx.logger.info(f"Embedded {len(vectors)} abstracts")

    # ── Step 3: Upsert into Qdrant ──
    def _upsert(_ctx):
        valid = [p for p in papers_data if p.get("abstract")]
        ids = [p["id"] for p in valid]
        payloads = [
            {
                "title": p["title"],
                "abstract": p["abstract"],
                "year": p.get("year"),
                "authors": p.get("authors", []),
                "source": p.get("source", "arxiv"),
            }
            for p in valid
        ]
        store = QdrantStorage()
        ingested = store.upsert(ids, vectors, payloads)
        skipped = len(papers_data) - ingested
        return IngestResult(ingested=ingested, skipped=skipped).model_dump()

    result = await ctx.step.run("upsert-to-qdrant", lambda: _upsert(ctx))
    ctx.logger.info(
        f"Ingested {result['ingested']} papers, skipped {result['skipped']}"
    )
    return result


# ─────────────────────────────────────────────
# FUNCTION 2 — Query papers
# ─────────────────────────────────────────────
# Triggered by: POST /query from Streamlit UI
# Steps:
#   1. search      — embed question, find top-k papers in Qdrant
#   2. answer      — Claude answers using retrieved papers as context
#   3. detect-gaps — Claude identifies unanswered research questions

@inngest_client.create_function(
    fn_id="RAG: Query Papers",
    trigger=inngest.TriggerEvent(event="rag/query_papers"),
)
async def rag_query_papers(ctx: inngest.Context):
    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))
    detect_gaps = bool(ctx.event.data.get("detect_gaps", True))

    # ── Step 1: Search Qdrant ──
    def _search(_ctx):
        query_vec = embed_texts([question])[0]
        store = QdrantStorage()
        result = store.search(query_vec, top_k)
        return result.model_dump()

    found_dict = await ctx.step.run("embed-and-search", lambda: _search(ctx))
    found = SearchResult(**found_dict)
    ctx.logger.info(f"Retrieved {len(found.papers)} papers for: '{question}'")

    # ── Step 2: Answer with Claude ──
    def _answer(_ctx):
        context_block = "\n\n---\n\n".join(found.contexts)
        system = (
            "You are a research assistant. "
            "Answer the question using ONLY the papers provided. "
            "If the papers do not contain enough information, say so clearly. "
            "Be concise and cite paper titles when making specific claims."
        )
        user = (
            f"Research papers:\n\n{context_block}\n\n"
            f"Question: {question}\n\nAnswer:"
        )
        return {"answer": ask_claude(system, user)}

    answered = await ctx.step.run("claude-answer", lambda: _answer(ctx))
    answer = answered["answer"]

    # ── Step 3: Detect research gaps ──
    gaps = []
    if detect_gaps:
        def _gaps(_ctx):
            context_block = "\n\n---\n\n".join(found.contexts)
            system = (
                "You are a research assistant identifying gaps in scientific literature. "
                "Based on the papers provided, identify 3 to 5 specific research questions "
                "that remain unanswered or underexplored. "
                "Return ONLY a numbered list of questions, nothing else."
            )
            user = (
                f"Research papers:\n\n{context_block}\n\n"
                f"Original question: {question}\n\n"
                "What important questions do these papers leave unanswered?"
            )
            raw = ask_claude(system, user)
            lines = [
                line.strip().lstrip("0123456789.-) ").strip()
                for line in raw.splitlines()
                if line.strip()
            ]
            return {"gaps": lines}

        gap_result = await ctx.step.run("detect-gaps", lambda: _gaps(ctx))
        gaps = gap_result["gaps"]
        ctx.logger.info(f"Detected {len(gaps)} research gaps")

    return QueryResult(
        answer=answer,
        sources=found.sources,
        num_contexts=len(found.papers),
        gaps=gaps,
    ).model_dump()


# ─────────────────────────────────────────────
# INNGEST FUNCTION 3 — Daily RAGAS evaluation
# ─────────────────────────────────────────────
# Runs automatically every morning at 9am.
# Samples from query_log.jsonl and scores with RAGAS.
# Appends results to eval_history.jsonl.
#
# Cron format: "0 9 * * *" = 9:00am every day
# To test manually, trigger from Inngest dashboard.

@inngest_client.create_function(
    fn_id="RAG: Daily Evaluation",
    trigger=inngest.TriggerCron(cron="0 9 * * *"),
)
async def daily_evaluation(ctx: inngest.Context):
    """
    Runs evaluate.py as a subprocess every morning.
    Logs output to uvicorn terminal.
    Scores are appended to eval_history.jsonl by evaluate.py itself.
    """
    ctx.logger.info("Starting daily RAGAS evaluation...")

    def _run_eval():
        result = subprocess.run(
            ["python", "evaluate.py"],
            capture_output=True,
            text=True,
        )
        return {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode,
        }

    result = await ctx.step.run("run-ragas-eval", lambda: _run_eval())

    ctx.logger.info(result["stdout"])

    if result["returncode"] != 0:
        ctx.logger.error(result["stderr"])
        raise Exception(f"Evaluation failed: {result['stderr']}")

    ctx.logger.info("Daily evaluation complete.")
    return {"status": "evaluation complete"}


# ─────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────

app = FastAPI(title="AI Co-scientist RAG API")

inngest.fast_api.serve(app, inngest_client, [rag_ingest_papers, rag_query_papers])


@app.get("/health")
def health():
    store = QdrantStorage()
    return {"status": "ok", "papers_in_db": store.count()}


@app.post("/ingest", response_model=dict)
async def ingest(request: IngestRequest):
    """
    Trigger the Inngest ingest function.
    Fetches papers from ArXiv and loads them into Qdrant.
    query and max_results can be configured in IngestRequest.
    """
    await inngest_client.send(inngest.Event(
        name="rag/ingest_papers",
        data={
            "query": request.query,
            "max_results": request.max_results,
        },
    ))
    return {
        "status": "ingestion triggered",
        "query": request.query,
        "max_results": request.max_results,
    }


@app.post("/query", response_model=QueryResult)
async def query(request: QueryRequest):
    """
    Run the full query pipeline synchronously.
    Used by streamlit_app.py to get answers in real time.
    """
    query_vec = embed_texts([request.question])[0]
    store = QdrantStorage()
    found = store.search(query_vec, request.top_k)

    context_block = "\n\n---\n\n".join(found.contexts)

    def _answer():
        return ask_claude(
            "You are a research assistant. "
            "Answer the question using ONLY the papers provided. "
            "Be concise and cite paper titles when making specific claims.",
            f"Papers:\n\n{context_block}\n\nQuestion: {request.question}\n\nAnswer:",
        )

    def _gaps():
        raw = ask_claude(
            "You are a research assistant. Based on these papers, identify "
            "3 to 5 specific unanswered research questions. "
            "Return ONLY a numbered list, nothing else.",
            f"Papers:\n\n{context_block}\n\n"
            f"Question asked: {request.question}\n\n"
            "What questions remain unanswered?",
        )
        return [
            line.strip().lstrip("0123456789.-) ").strip()
            for line in raw.splitlines()
            if line.strip()
        ]

    if request.detect_gaps:
        answer, gaps = await asyncio.gather(
            asyncio.to_thread(_answer),
            asyncio.to_thread(_gaps),
        )
    else:
        answer = await asyncio.to_thread(_answer)
        gaps = []

    # ── Log this query in the background ──
    # asyncio.create_task fires log_query() without awaiting it.
    # The response returns to the user immediately.
    # The log write happens concurrently in the background.

    asyncio.create_task(log_query(
        question=request.question,
        answer=answer,
        contexts=found.contexts,
    ))

    return QueryResult(
        answer=answer,
        sources=found.sources,
        num_contexts=len(found.papers),
        gaps=gaps,
    )


@app.get("/eval-history")
def eval_history():
    """
    Return the RAGAS evaluation history.
    Shows how scores have changed over time.
    """
    history = []
    try:
        with open(EVAL_LOG_FILE, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    history.append(json.loads(line))
    except FileNotFoundError:
        return {"history": [], "message": "No evaluations run yet."}

    return {"history": history}
