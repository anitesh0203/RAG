import chromadb
from pathlib import Path
from chromadb.config import Settings

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import CHROMA_DIR

# How many chunks to insert per batch — keeps memory usage flat
BATCH_SIZE = 100


def get_client() -> chromadb.ClientAPI:
    """
    Create a persistent ChromaDB client.
    Data survives process restarts — saved to CHROMA_DIR.
    """
    return chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False)
    )


def get_or_create_collection(client: chromadb.ClientAPI, repo_name: str):
    # Sanitise ONCE here — everything uses this function
    # so the name is always consistent no matter what comes in
    collection_name = repo_name.replace("-", "_").replace("/", "_").lower()
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def load_chunks(chunks: list[dict], repo_name: str) -> None:
    """
    Upsert all embedded chunks into ChromaDB.
    Upsert = insert if new, update if already exists.
    Safe to run multiple times on the same repo.
    """
    client = get_client()
    collection = get_or_create_collection(client, repo_name)

    total = len(chunks)
    print(f"Loading {total} chunks into collection '{repo_name}'...")

    # Process in batches to avoid memory spikes
    for batch_start in range(0, total, BATCH_SIZE):
        batch = chunks[batch_start : batch_start + BATCH_SIZE]

        ids         = []
        embeddings  = []
        documents   = []
        metadatas   = []

        for i, chunk in enumerate(batch):
            # Unique ID per chunk — file path + line number
            chunk_id = (
                f"{chunk['metadata']['file']}"
                f":{chunk['metadata'].get('start_line', 0)}"
                f":{chunk['metadata']['name']}"
            )
            # ChromaDB requires all metadata values to be str/int/float/bool
            safe_metadata = {
                k: str(v) if not isinstance(v, (str, int, float, bool)) else v
                for k, v in chunk["metadata"].items()
            }

            ids.append(chunk_id)
            embeddings.append(chunk["embedding"])
            documents.append(chunk["content"])
            metadatas.append(safe_metadata)

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        end = min(batch_start + BATCH_SIZE, total)
        print(f"  Upserted {end}/{total}")

    print(f"Done. Collection '{repo_name}' now has {collection.count()} chunks.")


def verify(repo_name: str, test_query_embedding: list[float], top_k: int = 3) -> None:
    """
    Smoke test — run a similarity search and print the top results.
    Confirms the index is working before we build retrieval on top of it.
    """
    client = get_client()
    collection = get_or_create_collection(client, repo_name)

    results = collection.query(
        query_embeddings=[test_query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    print(f"\nTop {top_k} results for test query:")
    for i, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    )):
        print(f"\n  [{i+1}] score: {1 - dist:.3f}")  # cosine: 1-distance = similarity
        print(f"       type : {meta.get('type')}")
        print(f"       name : {meta.get('name')}")
        print(f"       file : {meta.get('file')}")
        print(f"       lines: {meta.get('start_line')} → {meta.get('end_line')}")
        print(f"       preview: {doc[:120]}...")


# ── Full pipeline run ───────────────────────────────────
if __name__ == "__main__":
    from cloner import walk_files, clone_or_pull
    from chunker import chunk_file
    from embedder import embed_chunks, embed_query

    REPO_URL  = "https://github.com/spring-projects/spring-petclinic.git"
    REPO_NAME = "spring-petclinic"

    # Step 1 — clone / pull
    repo_path = clone_or_pull(REPO_URL)

    # Step 2 — walk files
    files = walk_files(repo_path)

    # Step 3 — chunk all files
    all_chunks = []
    for file_info in files:
        try:
            content = Path(file_info["path"]).read_text(errors="ignore")
            chunks = chunk_file(content, file_info)
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"Skipping {file_info['relative_path']}: {e}")

    print(f"Total chunks: {len(all_chunks)}")

    # Step 4 — embed
    embedded = embed_chunks(all_chunks)

    # Step 5 — load into ChromaDB
    load_chunks(embedded, REPO_NAME)

    # Step 6 — verify with a test query
    test_vec = embed_query("java main class")
    verify(REPO_NAME, test_vec)