# streamlit_app.py
#
# The frontend UI for the AI Co-scientist.
# Talks to the FastAPI backend at localhost:8000.
# Does not import any project modules directly —
# everything goes through HTTP requests.
#
# How Streamlit works:
#   Every time the user clicks or types, this entire
#   script reruns from top to bottom. Streamlit tracks
#   what changed and updates only that part of the page.
# uvicorn main:app --reload --port 8000

import streamlit as st
import requests

API_URL = "http://localhost:8000"

# ─────────────────────────────────────────────
# PAGE SETUP
# Must be the first Streamlit call in the file
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="AI Co-scientist",
    page_icon="🔬",
    layout="wide",  # uses full browser width
    initial_sidebar_state="expanded",
)

# Main page title and subtitle
st.title("🔬 AI Co-scientist")
st.caption(
    "Ask questions about AI research. "
    "Powered by ArXiv papers + Claude."
)

# ─────────────────────────────────────────────
# SIDEBAR
# Everything inside this block appears in the
# left panel of the page.
# ─────────────────────────────────────────────

with st.sidebar:
    # ── Database status ──
    st.header("📊 Database")

    # Call /health every time the page loads
    # to show how many papers are in Qdrant
    try:
        health_resp = requests.get(f"{API_URL}/health", timeout=3)
        health = health_resp.json()
        st.metric(
            label="Papers in database",
            value=health.get("papers_in_db", 0),
        )
        st.success("Backend connected ✓")
    except Exception:
        st.metric(label="Papers in database", value="—")
        st.error(
            "⚠️ Cannot reach backend.\n\n"
            "Make sure uvicorn is running:\n"
            "`uvicorn main:app --reload --port 8000`"
        )

    st.divider()

    # ── Ingest papers ──
    st.header("📥 Ingest Papers")
    st.caption(
        "Fetch papers from ArXiv and store them in Qdrant. "
        "Run this once before asking questions. "
        "Watch progress at localhost:8288"
    )

    arxiv_query = st.text_input(
        label="ArXiv search query",
        value="large language model AI",
        help="Papers matching this query will be fetched from ArXiv."
    )

    max_results = st.number_input(
        label="Max papers to fetch",
        min_value=50,
        max_value=1000,
        value=500,
        step=50,
        help="More papers = better answers but slower ingest."
    )

    # When this button is clicked, POST /ingest is called.
    # Inngest handles the background job — this returns immediately.
    if st.button("Fetch + Ingest", type="secondary", use_container_width=True):
        with st.spinner("Triggering ingest pipeline..."):
            try:
                resp = requests.post(
                    f"{API_URL}/ingest",
                    json={
                        "query": arxiv_query,
                        "max_results": int(max_results),
                    },
                    timeout=10,
                )
                if resp.status_code == 200:
                    st.success(
                        "✓ Ingest triggered!\n\n"
                        "Watch the 3 steps run at:\n"
                        "**localhost:8288**"
                    )
                else:
                    st.error(f"Error {resp.status_code}: {resp.text}")
            except Exception as e:
                st.error(f"Could not reach backend: {e}")

    st.divider()

    # ── Query settings ──
    st.header("⚙️ Query Settings")

    top_k = st.slider(
        label="Papers to retrieve",
        min_value=3,
        max_value=15,
        value=5,
        help=(
            "How many papers Qdrant returns for each question. "
            "More papers = more context for Claude but slower response."
        )
    )

    detect_gaps = st.toggle(
        label="Detect research gaps",
        value=True,
        help=(
            "After answering, Claude makes a second call to identify "
            "unanswered research questions from the retrieved papers. "
            "Turn off for faster responses."
        )
    )

# ─────────────────────────────────────────────
# MAIN AREA — question input and results
# Everything below appears in the main page area
# (to the right of the sidebar)
# ─────────────────────────────────────────────

st.subheader("Ask a Research Question")

question = st.text_input(
    label="Your question",
    placeholder="e.g. How do large language models learn from human feedback?",
    label_visibility="collapsed",  # hides the label since we have a subheader
)

# The Ask button — triggers POST /query
ask_clicked = st.button("Ask", type="primary", use_container_width=False)

# Only run when button is clicked AND there is a question
if ask_clicked and question.strip():

    with st.spinner("Searching papers and asking Claude..."):
        try:
            resp = requests.post(
                f"{API_URL}/query",
                json={
                    "question": question,
                    "top_k": top_k,
                    "detect_gaps": detect_gaps,
                },
                timeout=60,  # Claude can take up to ~30s — give it room
            )

            if resp.status_code == 200:
                result = resp.json()

                # ── Answer ──
                st.divider()
                st.subheader("💬 Answer")
                st.write(result["answer"])

                # ── Sources ──
                st.divider()
                st.subheader(
                    f"📄 Sources — {result['num_contexts']} papers retrieved"
                )
                for source in result["sources"]:
                    st.markdown(f"- {source}")

                # ── Research gaps ──
                if result.get("gaps"):
                    st.divider()
                    st.subheader("🧪 Research Gaps")
                    st.caption(
                        "Questions these papers leave unanswered — "
                        "potential directions for further research."
                    )
                    for i, gap in enumerate(result["gaps"], 1):
                        st.markdown(f"**{i}.** {gap}")

            elif resp.status_code == 422:
                st.error(
                    "Validation error — the request body was rejected. "
                    "Check that your question is not empty."
                )
            else:
                st.error(f"Error {resp.status_code}: {resp.text}")

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot reach the backend. "
                "Make sure uvicorn is running:\n\n"
                "`uvicorn main:app --reload --port 8000`"
            )
        except requests.exceptions.Timeout:
            st.error(
                "Request timed out. "
                "Claude may be taking longer than usual — try again."
            )
        except Exception as e:
            st.error(f"Something went wrong: {e}")

# Show a warning if button clicked but no question entered
elif ask_clicked and not question.strip():
    st.warning("Please enter a question before clicking Ask.")