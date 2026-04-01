from sentence_transformers import SentenceTransformer
from pathlib import Path

# Load once at module level — expensive to reload each time
MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

# How many chunks to embed in one batch — tune based on your RAM
BATCH_SIZE = 32


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Takes the list of chunks from chunker.py.
    Adds an 'embedding' key to each chunk in place.
    Returns the same list with embeddings attached.
    """
    if not chunks:
        return []

    print(f"Embedding {len(chunks)} chunks in batches of {BATCH_SIZE}...")

    # Pull out just the text content for embedding
    texts = [chunk["content"] for chunk in chunks]

    # Embed all texts in batches — returns a numpy array
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # cosine similarity works better normalized
    )

    # Attach each embedding back to its chunk
    for chunk, embedding in zip(chunks, embeddings):
        chunk["embedding"] = embedding.tolist()  # convert numpy → plain list

    print(f"Done. Each embedding has {len(chunks[0]['embedding'])} dimensions.")
    return chunks


def embed_query(query: str) -> list[float]:
    """
    Embed a single user query at retrieval time.
    Must use the same model as ingestion — otherwise vectors are incomparable.
    """
    embedding = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return embedding.tolist()


# ── Quick test ──────────────────────────────────────────
if __name__ == "__main__":
    from pathlib import Path
    from cloner import walk_files
    from chunker import chunk_file

    repo_path = Path(r"C:\Users\anite\Documents\RepoPolice\repo\spring-petclinic")
    files = walk_files(repo_path)

    # Collect all chunks
    all_chunks = []
    for file_info in files:
        try:
            content = Path(file_info["path"]).read_text(errors="ignore")
            chunks = chunk_file(content, file_info)
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"Skipping {file_info['relative_path']}: {e}")

    print(f"Total chunks to embed: {len(all_chunks)}")

    # Embed them
    embedded_chunks = embed_chunks(all_chunks)

    # Spot check
    sample = embedded_chunks[0]
    print(f"\nSample chunk: {sample['metadata']['name']}")
    print(f"Embedding dims: {len(sample['embedding'])}")
    print(f"First 5 values: {sample['embedding'][:5]}")

    # Test query embedding
    query_vec = embed_query("how does authentication work?")
    print(f"\nQuery embedding dims: {len(query_vec)}")