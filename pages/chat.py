import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
from ingestion.loader import get_client, get_or_create_collection
from retrieval.llm import ask_stream
from eval.tracer import log_trace
import time
# ── Page config ─────────────────────────────────────────
st.set_page_config(
    page_title="RepoPolice — Chat",
    page_icon="💬",
    layout="wide"
)

st.title("💬 Ask your repo")
st.caption("Ask any question about your indexed Java codebase")
st.divider()

# ── Sidebar — pick a repo ────────────────────────────────
with st.sidebar:
    st.header("Select Repo")

    try:
        client = get_client()
        collections = client.list_collections()
        collection_names = [col.name for col in collections]
    except Exception:
        collection_names = []

    if not collection_names:
        st.warning("No repos indexed yet. Go to the Ingestion page first.")
        st.stop()

    selected_repo = st.selectbox(
        "Repo collection",
        options=collection_names,
    )

    # Show chunk count
    try:
        col = client.get_collection(selected_repo)
        st.caption(f"{col.count()} chunks indexed")
    except Exception:
        pass

    st.divider()

    # Settings
    top_k = st.slider(
        "Chunks to retrieve",
        min_value=1,
        max_value=10,
        value=5,
        help="How many code chunks to fetch before sending to LLM"
    )

    if st.button("🗑️ Clear chat history"):
        st.session_state.messages = []
        st.rerun()

# ── Chat history — stored in session state ───────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show sources if they exist on this message
        if msg.get("sources"):
            with st.expander("📎 Sources", expanded=False):
                for src in msg["sources"]:
                    score_color = "green" if src["score"] > 0.6 else "orange"
                    st.markdown(
                        f"**{src['name']}** — `{src['file']}`  \n"
                        f"Lines {src['start_line']} → {src['end_line']} · "
                        f":{score_color}[score: {src['score']}]"
                    )

# ── Chat input ───────────────────────────────────────────
if prompt := st.chat_input("Ask something about the codebase..."):
    start_time = time.time()   # ← add this line

    # Add user message to history
    st.session_state.messages.append({
        "role":    "user",
        "content": prompt,
        "sources": None,
    })

    # Render user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # ── Stream assistant response ────────────────────────
    with st.chat_message("assistant"):
        answer_box = st.empty()
        full_answer = ""
        final_chunks = []

        try:
            for token, chunks in ask_stream(prompt, selected_repo, top_k):
                full_answer  += token
                final_chunks  = chunks
                # Live typing effect — ▌ acts as blinking cursor
                answer_box.markdown(full_answer + "▌")

            # Remove cursor when done
            answer_box.markdown(full_answer)
            log_trace(
                        question        = prompt,
                        answer          = full_answer,
                        chunks          = final_chunks,
                        collection_name = selected_repo,
                        latency_ms      = (time.time() - start_time) * 1000,
                    )
        except Exception as e:
            full_answer = f"❌ Error: {e}"
            answer_box.markdown(full_answer)

        # Show sources below the answer
        if final_chunks:
            from retrieval.prompt_builder import format_sources
            sources = format_sources(final_chunks)

            with st.expander("📎 Sources", expanded=True):
                for src in sources:
                    score_color = "green" if src["score"] > 0.6 else "orange"
                    st.markdown(
                        f"**{src['name']}** — `{src['file']}`  \n"
                        f"Lines {src['start_line']} → {src['end_line']} · "
                        f":{score_color}[score: {src['score']}]"
                    )
        else:
            sources = []

    # Save assistant message + sources to history
    st.session_state.messages.append({
        "role":    "assistant",
        "content": full_answer,
        "sources": sources if final_chunks else [],
    })