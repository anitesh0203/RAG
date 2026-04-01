from ingestion.loader import get_client, get_or_create_collection
from ingestion.embedder import embed_query

TOP_K = 5  # how many chunks to retrieve per query


def search(query: str, collection_name: str, top_k: int = TOP_K) -> list[dict]:
    """
    Embed the query and find the most similar chunks in ChromaDB.
    Returns a list of chunks with content + metadata + score.
    """
    # Embed the user query
    query_vec = embed_query(query)

    # Search ChromaDB
    client = get_client()
    collection = get_or_create_collection(client, collection_name)

    results = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    # Package results into clean dicts
    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "content":  doc,
            "metadata": meta,
            "score":    round(1 - dist, 3),  # cosine similarity 0→1
        })

    return chunks


# ── Quick test ───────────────────────────────────────────
if __name__ == "__main__":
    results = search(
        query="how does authentication work?",
        collection_name="spring_petclinic",
    )
    for i, chunk in enumerate(results):
        print(f"\n[{i+1}] score: {chunk['score']}")
        print(f"     name : {chunk['metadata'].get('name')}")
        print(f"     file : {chunk['metadata'].get('file')}")
        print(f"     preview: {chunk['content'][:100]}...")