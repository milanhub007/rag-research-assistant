# Production RAGAS evaluation script for the AI Co-scientist.
#
# What makes this production-grade vs the naive version:
#   - Reads real user queries from query_log.jsonl (not hardcoded questions)
#   - Samples randomly from the log (statistically representative)
#   - Appends scores with timestamp to eval_history.jsonl (tracks trends)
#   - Called automatically by Inngest daily_evaluation every morning
#   - Can also be run manually: python evaluate.py
#
# Before running:
#   1. Make sure uvicorn is running: uvicorn main:app --reload --port 8000
#   2. Make sure papers are ingested in Qdrant
#   3. Make sure you have asked at least a few questions (to populate query_log.jsonl)
#
# Install dependencies:
#   pip install ragas langchain-anthropic datasets

import json
import random
import sys
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

LOG_FILE = "query_log.jsonl"
EVAL_FILE = "eval_history.jsonl"
SAMPLE_SIZE = 20  # queries to evaluate per run


# 20 is statistically meaningful without being expensive
# increase to 50-100 for more reliable scores


# ─────────────────────────────────────────────
# STEP 1 — Load real queries from log file
# ─────────────────────────────────────────────
# Every question asked through the app is logged
# to query_log.jsonl by main.py's log_query().
# We read those real queries here instead of
# using hardcoded test questions.

def load_logged_queries(log_file: str, sample_size: int) -> list[dict]:
    """
    Read queries from query_log.jsonl and return a random sample.
    Each entry has: timestamp, question, answer, contexts.
    """
    queries = []

    try:
        with open(log_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        queries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue  # skip malformed lines
    except FileNotFoundError:
        print(f"ERROR: Log file '{log_file}' not found.")
        print("You need to ask some questions through the app first.")
        print("Go to http://localhost:8000/docs and use POST /query")
        sys.exit(1)

    if len(queries) == 0:
        print("ERROR: No queries in log file yet.")
        print("Ask some questions through the app first.")
        sys.exit(1)

    print(f"Found {len(queries)} logged queries total.")

    # Random sample — ensures evaluation is not biased
    # toward any particular type of question
    sample = random.sample(queries, min(sample_size, len(queries)))
    print(f"Sampled {len(sample)} queries for this evaluation run.\n")

    return sample


# ─────────────────────────────────────────────
# STEP 2 — Build RAGAS dataset
# ─────────────────────────────────────────────
# RAGAS expects a HuggingFace Dataset with
# specific column names: question, answer,
# contexts, ground_truth.
#
# Since we don't have human-verified ground truth,
# we use the logged answer as a proxy ground truth.
# This is imperfect but gives a useful signal for
# tracking trends — if faithfulness drops week over
# week, something in the pipeline changed.

def build_dataset(queries: list[dict]):
    from datasets import Dataset

    return Dataset.from_dict({
        "question": [q["question"] for q in queries],
        "answer": [q["answer"] for q in queries],
        # contexts must be list[list[str]] — one list per query
        "contexts": [
            q["contexts"] if isinstance(q["contexts"], list)
            else [q["contexts"]]
            for q in queries
        ],
        # Using logged answer as ground_truth proxy
        # Replace with human-verified answers for higher accuracy
        "ground_truth": [q["answer"] for q in queries],
    })


# ─────────────────────────────────────────────
# STEP 3 — Run RAGAS metrics
# ─────────────────────────────────────────────
# Three metrics chosen for maximum signal:
#
#   Faithfulness      — is Claude hallucinating?
#                       Most important metric for RAG.
#
#   Answer Relevancy  — does the answer address the question?
#                       Catches cases where retrieval is good
#                       but generation goes off topic.
#
#   Context Precision — are the right papers ranked first?
#                       Tells you if your embedding model and
#                       top_k setting are well calibrated.

def run_ragas_evaluation(dataset) -> dict:
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision
    from ragas.llms import LangchainLLMWrapper
    from langchain_anthropic import ChatAnthropic

    print("Setting up Claude as the RAGAS judge...")

    # Claude judges each metric — same model as your RAG pipeline
    # This will make ~(sample_size × 3) Claude API calls
    llm = LangchainLLMWrapper(
        ChatAnthropic(model="claude-sonnet-4-5")
    )

    print(f"Evaluating {len(dataset)} queries across 3 metrics...")
    print("This will take 2-5 minutes and use Claude API credits.\n")

    result = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
        ],
        llm=llm,
    )

    return result


# ─────────────────────────────────────────────
# STEP 4 — Save and display results
# ─────────────────────────────────────────────
# Scores are appended to eval_history.jsonl with
# a timestamp so you can track trends over time.
# Each line is one evaluation run.

def save_and_print_results(result: dict, sample_size: int):
    """
    Print scores to terminal and append to eval_history.jsonl.
    """

    faith = round(float(result.get("faithfulness", 0)), 4)
    relev = round(float(result.get("answer_relevancy", 0)), 4)
    prec = round(float(result.get("context_precision", 0)), 4)
    avg = round((faith + relev + prec) / 3, 4)

    # ── Print to terminal ──
    print("\n" + "=" * 52)
    print("  RAGAS EVALUATION RESULTS")
    print("=" * 52)
    print(f"  Timestamp          {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"  Queries evaluated  {sample_size}")
    print()

    for label, score in [
        ("Faithfulness", faith),
        ("Answer Relevancy", relev),
        ("Context Precision", prec),
    ]:
        filled = int(score * 20)
        bar = "█" * filled + "░" * (20 - filled)
        status = "✓" if score >= 0.7 else "⚠" if score >= 0.5 else "✗"
        print(f"  {status} {label:<20} {score:.3f}  [{bar}]")

    print()
    print(f"  Overall average:   {avg:.3f}")
    print("=" * 52)

    # ── Interpretation ──
    print("\nInterpretation:")
    if faith < 0.7:
        print("  ⚠ Faithfulness is low — Claude may be hallucinating.")
        print("    Fix: tighten the system prompt in ask_claude()")
    if relev < 0.7:
        print("  ⚠ Answer Relevancy is low — retrieved papers may not match questions.")
        print("    Fix: try a more specific ArXiv query when ingesting")
    if prec < 0.7:
        print("  ⚠ Context Precision is low — wrong papers are being ranked first.")
        print("    Fix: try increasing top_k or switching embedding model")
    if faith >= 0.7 and relev >= 0.7 and prec >= 0.7:
        print("  ✓ All metrics above 0.7 — system is performing well.")

    # ── Append to history file ──
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "sample_size": sample_size,
        "faithfulness": faith,
        "answer_relevancy": relev,
        "context_precision": prec,
        "average": avg,
    }

    with open(EVAL_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    print(f"\nScores appended to {EVAL_FILE}")
    print("View full history via GET /eval-history\n")


# ─────────────────────────────────────────────
# STEP 5 — Show score trend if history exists
# ─────────────────────────────────────────────

def print_trend():
    """
    Show the last 5 evaluation runs so you can
    see if scores are improving or degrading.
    """
    history = []
    try:
        with open(EVAL_FILE, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    history.append(json.loads(line))
    except FileNotFoundError:
        return

    if len(history) < 2:
        return  # need at least 2 runs to show a trend

    print("─" * 52)
    print("  Score trend (last 5 runs):")
    print(f"  {'Date':<12} {'Faith':>6} {'Relev':>6} {'Prec':>6} {'Avg':>6}")
    print("  " + "─" * 40)

    for entry in history[-5:]:
        date = entry["timestamp"][:10]
        print(
            f"  {date:<12} "
            f"{entry['faithfulness']:>6.3f} "
            f"{entry['answer_relevancy']:>6.3f} "
            f"{entry['context_precision']:>6.3f} "
            f"{entry['average']:>6.3f}"
        )
    print("─" * 52 + "\n")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 52)
    print("  AI Co-scientist — RAGAS Evaluation")
    print("  Production mode: sampling from query_log.jsonl")
    print("=" * 52 + "\n")

    # Load real queries from log
    queries = load_logged_queries(LOG_FILE, SAMPLE_SIZE)

    # Build dataset
    dataset = build_dataset(queries)

    # Run RAGAS
    result = run_ragas_evaluation(dataset)

    # Save and display
    save_and_print_results(result, len(queries))

    # Show trend
    print_trend()

