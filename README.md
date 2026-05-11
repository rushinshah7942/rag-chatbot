# RAG Chatbot

A fully local Retrieval-Augmented Generation (RAG) chatbot. Bring any documents — websites, PDFs, Markdown files, or internal wikis — and ask questions. Every answer is cited with the exact source it came from.

![RAG Chatbot Screenshot](https://placehold.co/800x400?text=RAG+Chatbot)

## Features

- **Crawl any website** — paste a URL, set a prefix filter, and the bot indexes the whole section
- **Upload files** — PDF, Markdown, plain text, DOCX
- **Local folder ingestion** — point at a directory and ingest everything recursively
- **Authenticated sites** — pass session cookies to index internal / behind-login documentation
- **Citations on every answer** — responses include `[Source N]` links back to original pages
- **Source filtering** — ask questions against all docs or a specific source only
- **Streaming responses** — token-by-token output via Claude or OpenAI
- **Local embeddings** — runs ONNX `all-MiniLM-L6-v2` with no API key (or switch to OpenAI)

## Architecture

```
User question
     │
     ▼
[ONNX / OpenAI Embeddings]
     │  embed query
     ▼
[ChromaDB — HNSW index]  ← top-K chunks (cosine similarity)
     │
     ▼
[Claude / OpenAI LLM]  ← system prompt + retrieved context
     │
     ▼
Answer with [Source N] citations
```

### Key components

| Component | Default | Alternatives |
|---|---|---|
| Embeddings | `all-MiniLM-L6-v2` (ONNX, local) | OpenAI `text-embedding-3-small` |
| Vector DB | ChromaDB (persistent local) | Swap `vector_store/store.py` |
| LLM | Claude `claude-sonnet-4-6` | Any OpenAI-compatible model |
| Chunking | Paragraph-aware, 400 words + 60 overlap | Configurable via `.env` |
| UI | Streamlit | — |

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/rushinshah7942/rag-chatbot.git
cd rag-chatbot

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
```

Edit `.env` — at minimum set your LLM key:

```env
ANTHROPIC_API_KEY=sk-ant-...   # if using Claude (default)
# or
OPENAI_API_KEY=sk-...          # if using OpenAI
LLM_PROVIDER=openai
```

No key needed for embeddings — the ONNX model runs locally.

### 3. Run

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

## Adding documents

Go to **Manage Knowledge Base** in the sidebar. Three methods:

### Crawl a website
1. Paste the starting URL (e.g. a docs home page)
2. Set the URL prefix — crawler only follows links within this prefix
3. Give it a label
4. Click **Start crawl**

For authenticated sites: expand the auth options and paste your browser session cookies as JSON (DevTools → Application → Cookies).

### Upload files
Drag and drop PDF, Markdown, or text files directly in the browser. Supports `.pdf`, `.md`, `.txt`, `.mdx`, `.docx`.

### Local folder
Enter the full path to a folder on your machine. All supported files are loaded recursively.

## Configuration reference

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Required for Claude |
| `OPENAI_API_KEY` | — | Required for OpenAI LLM or embeddings |
| `LLM_PROVIDER` | `claude` | `claude` or `openai` |
| `CLAUDE_MODEL` | `claude-sonnet-4-6` | Any Claude model ID |
| `OPENAI_MODEL` | `gpt-4o-mini` | Any OpenAI chat model |
| `EMBEDDING_PROVIDER` | `onnx` | `onnx` (local) or `openai` |
| `CHUNK_SIZE` | `400` | Words per chunk |
| `CHUNK_OVERLAP` | `60` | Overlap between chunks |
| `TOP_K` | `5` | Chunks retrieved per query |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Where ChromaDB stores data |
| `SCRAPE_DELAY` | `0.5` | Seconds between page fetches |

## Scaling

| Scale | Chunks | Recommended embedding |
|---|---|---|
| < 5k chunks | Any | ONNX (local, free) |
| 5k – 100k chunks | Medium | OpenAI `text-embedding-3-small` |
| > 100k chunks | Large | OpenAI + hosted vector DB (Pinecone / Weaviate) |

## License

MIT
