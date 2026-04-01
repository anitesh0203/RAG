import sys
import os

# Make sure Python can find the ingestion/ folder
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
from pathlib import Path
import time



import streamlit as st
from pathlib import Path
import time

# Import our ingestion modules
from ingestion.cloner import clone_or_pull, walk_files
from ingestion.chunker import chunk_file
from ingestion.embedder import embed_chunks, embed_query
from ingestion.loader import load_chunks, verify, get_client, get_or_create_collection

# ── Page config ─────────────────────────────────────────
st.set_page_config(
    page_title="RepoPolice",
    page_icon="🔍",
    layout="wide"
)

# ── Header ───────────────────────────────────────────────
st.title("🔍 RepoPolice")
st.caption("Codebase Intelligence — index any Java repo and ask questions about it")
st.divider()

# ── Sidebar — indexed repos ──────────────────────────────
with st.sidebar:
    st.header("Indexed Repos")

    # Show all existing collections in ChromaDB
    try:
        client = get_client()
        collections = client.list_collections()

        if collections:
            for col in collections:
                # Count chunks in each collection
                count = client.get_collection(col.name).count()
                st.success(f"**{col.name}** — {count} chunks")
        else:
            st.info("No repos indexed yet.")
    except Exception as e:
        st.warning(f"ChromaDB not reachable: {e}")

    st.divider()
    st.caption("Each repo is stored as a separate collection in ChromaDB.")


# ── Main — ingestion form ────────────────────────────────
st.subheader("Add a Repository")

with st.form("ingest_form"):
    repo_url = st.text_input(
        "GitHub repo URL",
        placeholder="https://github.com/spring-projects/spring-petclinic.git",
    )

    col1, col2 = st.columns(2)
    with col1:
        branch = st.text_input("Branch", value="main")
    with col2:
        collection_name = st.text_input(
            "Collection name",
            placeholder="auto-generated from repo name",
        )

    test_query = st.text_input(
        "Verification query (optional)",
        value="how does authentication work?",
        help="After indexing, we run this query to verify the index is working."
    )

    submitted = st.form_submit_button("🚀 Start Ingestion", use_container_width=True)


# ── Pipeline execution ───────────────────────────────────
if submitted:
    if not repo_url.strip():
        st.error("Please enter a repo URL.")
        st.stop()

    st.divider()
    st.subheader("Pipeline Progress")

    # Derive collection name from URL if not provided
    if not collection_name.strip():
        collection_name = repo_url.rstrip("/").split("/")[-1].replace(".git", "")

    # We'll track overall success
    success = True

    # ── Step 1: Clone ──────────────────────────────────
    with st.status("Step 1 — Cloning repository...", expanded=True) as status:
        try:
            st.write(f"Cloning `{repo_url}`...")
            repo_path = clone_or_pull(repo_url)
            st.write(f"✅ Cloned to `{repo_path}`")
            status.update(label="Step 1 — Clone complete ✅", state="complete")
        except Exception as e:
            status.update(label="Step 1 — Clone failed ❌", state="error")
            st.error(f"Clone failed: {e}")
            st.stop()

    # ── Step 2: Walk files ─────────────────────────────
    with st.status("Step 2 — Scanning files...", expanded=True) as status:
        try:
            files = walk_files(repo_path)
            st.write(f"✅ Found **{len(files)} files** to process")

            # Show a breakdown by file type
            ext_counts = {}
            for f in files:
                ext = f["extension"]
                ext_counts[ext] = ext_counts.get(ext, 0) + 1

            cols = st.columns(len(ext_counts))
            for i, (ext, count) in enumerate(ext_counts.items()):
                cols[i].metric(ext, count)

            status.update(label="Step 2 — File scan complete ✅", state="complete")
        except Exception as e:
            status.update(label="Step 2 — Scan failed ❌", state="error")
            st.error(f"File scan failed: {e}")
            st.stop()

    # ── Step 3: Chunk ──────────────────────────────────
    with st.status("Step 3 — Chunking files...", expanded=True) as status:
        try:
            all_chunks = []
            skipped = 0
            progress = st.progress(0, text="Chunking...")

            for idx, file_info in enumerate(files):
                try:
                    content = Path(file_info["path"]).read_text(errors="ignore")
                    chunks = chunk_file(content, file_info)
                    all_chunks.extend(chunks)
                except Exception:
                    skipped += 1

                # Update progress bar
                progress.progress(
                    (idx + 1) / len(files),
                    text=f"Chunking file {idx + 1}/{len(files)}..."
                )

            progress.empty()
            st.write(f"✅ Created **{len(all_chunks)} chunks** ({skipped} files skipped)")
            status.update(label="Step 3 — Chunking complete ✅", state="complete")
        except Exception as e:
            status.update(label="Step 3 — Chunking failed ❌", state="error")
            st.error(f"Chunking failed: {e}")
            st.stop()

    # ── Step 4: Embed ──────────────────────────────────
    with st.status("Step 4 — Embedding chunks...", expanded=True) as status:
        try:
            st.write("Loading sentence-transformers model (first run downloads ~90MB)...")
            progress = st.progress(0, text="Embedding...")

            # Embed in batches with live progress
            from ingestion.embedder import model, BATCH_SIZE
            import numpy as np

            texts = [chunk["content"] for chunk in all_chunks]
            total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE
            embedded_chunks = all_chunks.copy()

            for batch_idx in range(total_batches):
                start = batch_idx * BATCH_SIZE
                end   = min(start + BATCH_SIZE, len(texts))
                batch_texts = texts[start:end]

                embeddings = model.encode(
                    batch_texts,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                )

                for i, emb in enumerate(embeddings):
                    embedded_chunks[start + i]["embedding"] = emb.tolist()

                progress.progress(
                    (batch_idx + 1) / total_batches,
                    text=f"Embedding batch {batch_idx + 1}/{total_batches}..."
                )

            progress.empty()
            st.write(f"✅ Embedded **{len(embedded_chunks)} chunks** (384 dims each)")
            status.update(label="Step 4 — Embedding complete ✅", state="complete")
        except Exception as e:
            status.update(label="Step 4 — Embedding failed ❌", state="error")
            st.error(f"Embedding failed: {e}")
            st.stop()

    # ── Step 5: Store ──────────────────────────────────
    with st.status("Step 5 — Storing in ChromaDB...", expanded=True) as status:
        try:
            print(f"DEBUG loading into collection: '{collection_name}'")

            load_chunks(embedded_chunks, collection_name)
            st.write(f"✅ Stored **{len(embedded_chunks)} chunks** in collection `{collection_name}`")
            status.update(label="Step 5 — Storage complete ✅", state="complete")
        except Exception as e:
            status.update(label="Step 5 — Storage failed ❌", state="error")
            st.error(f"Storage failed: {e}")
            st.stop()

    # ── Step 6: Verify ─────────────────────────────────
# ── All done ───────────────────────────────────────
    st.divider()
    st.success(f"🎉 Repo **{collection_name}** is fully indexed and ready to query!")
    st.balloons()

# ── Verification — separate section ─────────────────────
st.divider()
st.subheader("🔎 Verify Index")
st.caption("Test your indexed repo by running a similarity search — no LLM involved yet, just raw chunk retrieval.")

# Let user pick which collection to verify
try:
    client = get_client()
    collections = client.list_collections()
    collection_names = [col.name for col in collections]
except Exception:
    collection_names = []

if not collection_names:
    st.info("No repos indexed yet. Index a repo above first.")
else:
    selected_collection = st.selectbox(
        "Select a repo to verify",
        options=collection_names,
    )

    verify_query = st.text_input(
        "Enter a test query",
        placeholder="how does authentication work?",
        key="verify_query_input"
    )

    top_k = st.slider("Number of results", min_value=1, max_value=10, value=3)

    if st.button("🔍 Run verification", use_container_width=True):
        if not verify_query.strip():
            st.warning("Please enter a query.")
        else:
            with st.spinner("Searching..."):
                try:
                    from ingestion.embedder import embed_query

                    # Embed the query
                    test_vec = embed_query(verify_query)

                    # Search ChromaDB
                    collection = get_or_create_collection(client, selected_collection)
                    results = collection.query(
                        query_embeddings=[test_vec],
                        n_results=top_k,
                        include=["documents", "metadatas", "distances"],
                    )

                    st.success(f"Top {top_k} results for: *\"{verify_query}\"*")

                    for i, (doc, meta, dist) in enumerate(zip(
                        results["documents"][0],
                        results["metadatas"][0],
                        results["distances"][0],
                    )):
                        score = round(1 - dist, 3)
                        with st.expander(
                            f"[{i+1}]  {meta.get('name')}  —  score: {score}",
                            expanded=(i == 0)  # auto-open the top result
                        ):
                            st.caption(
                                f"`{meta.get('file')}`  "
                                f"lines {meta.get('start_line')} → {meta.get('end_line')}  "
                                f"·  type: `{meta.get('type')}`"
                            )
                            st.code(doc[:500], language="java")

                except Exception as e:
                    st.error(f"Verification failed: {e}")

    # ── All done ───────────────────────────────────────
    st.divider()
    st.success(f"🎉 Repo **{collection_name}** is fully indexed and ready to query!")
    st.balloons()
