# RepoPolice 🔍
> Ask natural language questions about any Java GitHub repository

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

RepoPolice is a **production-grade RAG (Retrieval Augmented Generation) system** that lets you index any Java GitHub repository and ask natural language questions about the codebase. It retrieves relevant code chunks and generates grounded answers using a free LLM — with every query traced and evaluated for quality.

---

## Demo

```
Q: How does the Owner class work?

A: The Owner class extends the Person base class and manages a collection
   of Pet objects. It exposes addPet() and getPets() methods, and is
   annotated with @Entity mapping to the "owners" table...

Sources:
  Owner.java        src/main/java/.../owner/Owner.java        score: 0.821
  Person.java       src/main/java/.../model/Person.java       score: 0.764
  OwnerController   src/main/java/.../owner/OwnerController   score: 0.701
```

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Streamlit UI                       │
│   Ingestion Page │ Chat Page │ Dashboard Page        │
└────────────┬─────────────────────────┬──────────────┘
             │                         │
     ┌───────▼────────┐      ┌─────────▼────────┐
     │   Ingestion    │      │    Retrieval      │
     │                │      │                   │
     │ cloner.py      │      │ search.py         │
     │ chunker.py     │      │ prompt_builder.py │
     │ embedder.py    │      │ llm.py            │
     │ loader.py      │      └─────────┬─────────┘
     └───────┬────────┘                │
             │                         │
     ┌───────▼─────────────────────────▼────────┐
     │              ChromaDB                     │
     │     One collection per repo               │
     └───────────────────────────────────────────┘
                         │
             ┌───────────▼───────────┐
             │    Eval / Observability│
             │  tracer.py            │
             │  ragas_runner.py      │
             └───────────────────────┘
```

### Key architectural decisions

**AST-aware chunking** — Java files are parsed with `javalang` to extract classes, methods, and constructors as logical units. Markdown files are split by headings. This preserves semantic boundaries rather than splitting on arbitrary token counts.

**Per-repo ChromaDB collections** — each indexed repo gets its own isolated collection. This enables multi-repo support and clean separation of vector spaces.

**Offline eval pipeline** — RAGAS scoring runs as a separate batch process, not inline with queries. This keeps chat latency low while still measuring faithfulness and answer relevancy on every traced query.

**Centralised config** — all paths and constants live in `config.py`. No hardcoded paths scattered across files.

---

## Tech stack

| Layer | Tool | Why |
|---|---|---|
| Repo cloning | GitPython | Clone and pull any public repo |
| Java parsing | javalang | AST-aware chunking for Java |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` | Fully local, no API cost |
| Vector store | ChromaDB | Zero-setup persistent vector DB |
| LLM | Groq `llama-3.3-70b-versatile` | Free API, very fast |
| UI | Streamlit | Multi-page app, rapid development |
| Eval | RAGAS | Faithfulness + answer relevancy scoring |
| Tracing | Custom JSON tracer | Per-query observability |

**Fully free and open source** — no OpenAI API key, no paid vector DB, no cloud costs.

---

## Project structure

```
RepoPolice/
├── app.py                      # Ingestion UI
├── config.py                   # Centralised path constants
├── .env                        # GROQ_API_KEY (never committed)
│
├── ingestion/
│   ├── cloner.py               # Clone + walk repo file tree
│   ├── chunker.py              # AST chunking (Java) + heading split (MD)
│   ├── embedder.py             # Local embeddings via sentence-transformers
│   └── loader.py               # Write chunks + embeddings to ChromaDB
│
├── retrieval/
│   ├── search.py               # Query ChromaDB for similar chunks
│   ├── prompt_builder.py       # Assemble context + question for LLM
│   └── llm.py                  # Groq API call + streaming
│
├── eval/
│   ├── tracer.py               # Log every query to traces.json
│   ├── ragas_runner.py         # Offline RAGAS scoring
│   └── traces.json             # Auto-generated query log
│
├── pages/
│   ├── chat.py                 # Chat UI with streaming + citations
│   └── dashboard.py            # Metrics, RAGAS scores, query history
│
├── repo/                       # Cloned repos (gitignored)
├── chroma_store/               # ChromaDB data (gitignored)
├── models/                     # Cached embedding model (gitignored)
└── requirements.txt
```

---

## Getting started

### Prerequisites

- Python 3.11+
- Git

### Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/RepoPolice.git
cd RepoPolice

# Install dependencies
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Edit .env and add your Groq API key
# Get a free key at https://console.groq.com
```

### Run

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

### Usage

**1. Index a repo**
- Go to the main page
- Paste any public Java GitHub URL
- Hit **Start Ingestion** and watch the pipeline run

**2. Ask questions**
- Go to the **Chat** page
- Select your indexed repo
- Ask anything about the codebase

**3. View metrics**
- Go to the **Dashboard** page
- See latency, retrieval scores, and query history

**4. Run RAGAS evaluation** (optional)
```bash
python -m eval.ragas_runner
```
Scores will appear in the dashboard automatically.

---

## How it works

### Ingestion pipeline

```
GitHub URL
    ↓
GitPython clones repo locally
    ↓
Walk file tree — filter .java, .md, .xml, .properties
    ↓
Route by extension:
  .java → javalang AST parser → extract classes, methods, constructors
  .md   → regex split on ## headings
  other → token-window fallback
    ↓
sentence-transformers embeds each chunk (384 dims, fully local)
    ↓
ChromaDB upserts chunks + embeddings + metadata
```

### Retrieval pipeline

```
User question
    ↓
Embed with same model (critical — must match ingestion)
    ↓
ChromaDB cosine similarity search → top 5 chunks
    ↓
Chunks + metadata assembled into prompt context
    ↓
Groq LLM generates answer, streamed token by token
    ↓
Answer + source citations shown in UI
    ↓
Full trace logged to traces.json
```

### Eval pipeline

```
traces.json (unscored entries)
    ↓
RAGAS uses Groq as judge LLM:
  Faithfulness     → are claims supported by retrieved chunks?
  Answer relevancy → does the answer address the question?
    ↓
Scores written back into traces.json
    ↓
Dashboard displays trends over time
```

---

## Requirements

```
gitpython
javalang
sentence-transformers
chromadb
groq
python-dotenv
streamlit
ragas
datasets
langchain-groq
langchain-huggingface
pandas
```

---

## What I learned building this

- **Chunking strategy matters more than model choice** — AST-aware chunking produced dramatically better retrieval than naive token-window splitting
- **Embedding model consistency is critical** — using different models for ingestion and retrieval produces near-zero similarity scores
- **Offline eval is the right pattern** — RAGAS scoring adds 3-4 LLM calls per trace, making it unsuitable for real-time use
- **Config centralisation saves hours of debugging** — hardcoded paths across multiple files was the single biggest source of bugs during development

---

## Roadmap

- [ ] FastAPI backend for REST API access
- [ ] Hybrid search — BM25 + dense retrieval
- [ ] Cross-encoder re-ranking
- [ ] Support for more languages (Python, TypeScript)
- [ ] Docker compose for one-command setup
- [ ] Deployment guide (Railway / Render)

---

## License

MIT