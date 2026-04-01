import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from groq import Groq
from dotenv import load_dotenv
from retrieval.search import search
from retrieval.prompt_builder import build_prompt, format_sources

load_dotenv()

# Free fast model on Groq — great for code Q&A
GROQ_MODEL = "llama-3.3-70b-versatile"
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def ask(query: str, collection_name: str, top_k: int = 5) -> dict:
    """
    Full RAG pipeline in one call:
    1. Search ChromaDB for relevant chunks
    2. Build prompt with context
    3. Call Groq LLM
    4. Return answer + sources
    """
    # Step 1 — retrieve
    chunks = search(query, collection_name, top_k)

    if not chunks:
        return {
            "answer":  "No relevant code found in the index for this query.",
            "sources": [],
            "chunks":  [],
        }

    # Step 2 — build prompt
    messages = build_prompt(query, chunks)

    # Step 3 — call Groq
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.2,   # low temp = more factual, less creative
        max_tokens=1024,
    )

    answer = response.choices[0].message.content

    # Step 4 — return everything
    return {
        "answer":  answer,
        "sources": format_sources(chunks),
        "chunks":  chunks,
    }

def ask_stream(query: str, collection_name: str, top_k: int = 5):
    """
    Streams answer tokens one by one.
    Yields (token, chunks) on each token.
    chunks is the same list throughout — retrieved once upfront.
    """
    # Step 1 — retrieve chunks from ChromaDB
    chunks = search(query, collection_name, top_k)

    if not chunks:
        yield "I couldn't find relevant code for that query. Try rephrasing or check that the repo is indexed.", []
        return

    # Step 2 — build prompt
    messages = build_prompt(query, chunks)

    # Step 3 — stream from Groq
    try:
        stream = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=1024,
            stream=True,
        )

        for chunk in stream:
            token = chunk.choices[0].delta.content
            if token:
                yield token, chunks

    except Exception as e:
        yield f"❌ Groq API error: {e}", []
        return



# ── Quick test ───────────────────────────────────────────
if __name__ == "__main__":
    result = ask(
        query="can you draw a mental model on the structure of the spring app ?",
        collection_name="spring_petclinic",
    )
    print(result["answer"])
    print("\nSources:")
    for s in result["sources"]:
        print(f"  {s['name']}  |  {s['file']}  |  score: {s['score']}")