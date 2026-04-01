import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json
import time
from datetime import datetime
from pathlib import Path
from config import BASE_DIR

# Where traces are saved
TRACES_FILE = BASE_DIR / "eval" / "traces.json"


def _load_traces() -> list:
    """Read existing traces from disk."""
    if not TRACES_FILE.exists():
        return []
    try:
        with open(TRACES_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []


def _save_traces(traces: list) -> None:
    """Write traces back to disk."""
    TRACES_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(TRACES_FILE, "w") as f:
        json.dump(traces, f, indent=2)


def log_trace(
    question:        str,
    answer:          str,
    chunks:          list[dict],
    collection_name: str,
    latency_ms:      float,
) -> dict:
    """
    Log one complete RAG interaction.
    Called from chat.py after every answer is streamed.
    Returns the trace dict so caller can use it if needed.
    """
    # Extract just the content from each chunk for storage
    contexts = [chunk["content"] for chunk in chunks]
    sources  = [
        {
            "name":  chunk["metadata"].get("name"),
            "file":  chunk["metadata"].get("file"),
            "score": chunk["score"],
        }
        for chunk in chunks
    ]

    trace = {
        "id":              f"trace_{int(time.time()*1000)}",
        "timestamp":       datetime.now().isoformat(),
        "collection":      collection_name,
        "question":        question,
        "answer":          answer,
        "contexts":        contexts,   # raw chunk text — needed for RAGAS
        "sources":         sources,    # file citations
        "latency_ms":      round(latency_ms, 2),
        "num_chunks":      len(chunks),
        "avg_chunk_score": round(
            sum(c["score"] for c in chunks) / len(chunks), 3
        ) if chunks else 0,
        "ragas_scores":    None,       # filled in later by ragas_runner.py
    }

    # Append to existing traces and save
    traces = _load_traces()
    traces.append(trace)
    _save_traces(traces)

    print(f"Trace logged: {trace['id']}  latency: {latency_ms:.0f}ms")
    return trace


def get_all_traces(collection_name: str = None) -> list:
    """
    Return all traces, optionally filtered by collection.
    Used by dashboard.py to display metrics.
    """
    traces = _load_traces()
    if collection_name:
        traces = [t for t in traces if t["collection"] == collection_name]
    return traces


def get_unscored_traces() -> list:
    """
    Return traces that haven't been scored by RAGAS yet.
    Used by ragas_runner.py to know what to evaluate.
    """
    return [t for t in _load_traces() if t["ragas_scores"] is None]


def update_trace_scores(trace_id: str, scores: dict) -> None:
    """
    After RAGAS scores a trace, write the scores back into it.
    """
    traces = _load_traces()
    for trace in traces:
        if trace["id"] == trace_id:
            trace["ragas_scores"] = scores
            break
    _save_traces(traces)
    print(f"Scores saved for {trace_id}: {scores}")