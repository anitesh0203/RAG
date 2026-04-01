def build_prompt(query: str, chunks: list[dict]) -> list[dict]:
    """
    Assemble retrieved chunks + user question into
    a message list ready for the Groq chat API.
    """

    # Build a context block from all retrieved chunks
    context_parts = []
    for i, chunk in enumerate(chunks):
        meta = chunk["metadata"]
        context_parts.append(
            f"--- Chunk {i+1} ---\n"
            f"File: {meta.get('file')}\n"
            f"Type: {meta.get('type')}  Name: {meta.get('name')}\n"
            f"Lines: {meta.get('start_line')} → {meta.get('end_line')}\n\n"
            f"{chunk['content']}"
        )

    context = "\n\n".join(context_parts)

    # System prompt — tells the LLM its role and constraints
    system_prompt = """You are a senior software engineer helping a developer \
understand a Java codebase. You are given relevant code snippets retrieved \
from the repo. Answer the user's question using ONLY the provided code context. 

Rules:
- Be concise and specific
- Reference file names and method names when relevant
- If the context doesn't contain enough info, say so honestly
- Format code references like `ClassName.methodName()`"""

    # Return as Groq chat messages format
    return [
        {"role": "system",    "content": system_prompt},
        {"role": "user",      "content": f"Code context:\n\n{context}\n\nQuestion: {query}"},
    ]


def format_sources(chunks: list[dict]) -> list[dict]:
    """
    Extract clean source citations from chunks.
    Used to show 'sources' below the LLM answer in the UI.
    """
    sources = []
    for chunk in chunks:
        meta = chunk["metadata"]
        sources.append({
            "name":       meta.get("name", "unknown"),
            "file":       meta.get("file", "unknown"),
            "type":       meta.get("type", "unknown"),
            "start_line": meta.get("start_line", "?"),
            "end_line":   meta.get("end_line", "?"),
            "score":      chunk["score"],
        })
    return sources