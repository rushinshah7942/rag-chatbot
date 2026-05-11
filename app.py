"""
RAG Chatbot — bring your own documents.
Run: streamlit run app.py
"""

import json
import logging
import os

import streamlit as st

logging.basicConfig(level=logging.INFO)

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── shared resources ──────────────────────────────────────────────────────────

@st.cache_resource
def _store():
    from vector_store.store import VectorStore
    return VectorStore()

@st.cache_resource
def _retriever(_store):
    from retrieval.retriever import Retriever
    return Retriever(store=_store)

store     = _store()
retriever = _retriever(store)


# ── helpers ───────────────────────────────────────────────────────────────────

def reload():
    st.cache_resource.clear()
    st.rerun()


def source_badge(label: str) -> str:
    return f"`{label}`"


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"📎 {len(sources)} source(s) referenced", expanded=False):
        for i, s in enumerate(sources, 1):
            bar = "█" * int(s["score"] * 10) + "░" * (10 - int(s["score"] * 10))
            url = s["url"]
            title = s["title"] or url
            st.markdown(
                f"**[{i}] [{title}]({url})**  \n"
                f"{source_badge(s['source'])} · `{s['section']}`  \n"
                f"Relevance `{bar}` **{s['score']:.2f}**"
            )


# ── sidebar navigation ────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🧠 RAG Chatbot")
    st.caption("Chat with your own documents")
    st.divider()

    page = st.radio(
        "Navigation",
        ["💬 Chat", "📥 Manage Knowledge Base", "⚙️ Settings"],
        label_visibility="collapsed",
    )

    st.divider()
    stats = store.stats()
    col1, col2 = st.columns(2)
    col1.metric("Chunks", stats["total_chunks"])
    col2.metric("Sources", len(store.sources()))


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MANAGE KNOWLEDGE BASE
# ══════════════════════════════════════════════════════════════════════════════

if page == "📥 Manage Knowledge Base":

    st.title("📥 Manage Knowledge Base")
    st.markdown(
        "Add documents to the vector store. The chatbot can only answer from what you ingest here."
    )

    # ── How it works callout ──────────────────────────────────────────────────

    with st.expander("ℹ️ How ingestion works — read first", expanded=stats["total_chunks"] == 0):
        st.markdown("""
**Three steps happen automatically when you add a source:**

| Step | What happens |
|---|---|
| **1. Fetch** | Pages are downloaded (URL crawl) or read from disk |
| **2. Chunk** | Text is split into ~400-word overlapping windows |
| **3. Embed & store** | Each chunk is converted to a 384-dim vector and saved in ChromaDB |

**Then, when you ask a question:**
- Your question is embedded with the same model
- The top-5 most similar chunks are retrieved (cosine similarity)
- Claude reads those chunks and writes an answer with citations

**Tips for best results:**
- Use a specific URL prefix filter so the crawler doesn't wander outside the docs
- For large sites start with `Max pages = 50` to test before going higher
- PDFs work best when the text is selectable (not scanned images)
- Label each source clearly — you can filter by source in Chat
""")

    st.divider()

    # ── Tab layout for ingestion methods ─────────────────────────────────────

    tab_url, tab_file, tab_dir = st.tabs([
        "🌐 Crawl a Website", "📄 Upload Files", "📁 Local Folder"
    ])

    # ── Tab 1: URL crawl ──────────────────────────────────────────────────────

    with tab_url:
        st.subheader("Crawl a website or documentation site")

        st.markdown("""
**Steps:**
1. Paste the starting URL (e.g. a docs home page or a specific section)
2. Set the URL prefix — crawler will **only follow links that start with this prefix**
3. Give it a label so you can identify and filter this source later
4. Optionally paste session cookies for authenticated / internal sites
5. Click **Start crawl**
""")

        col_a, col_b = st.columns([3, 1])
        root_url  = col_a.text_input("Starting URL *", placeholder="https://docs.example.com/guide/introduction")
        max_pages = col_b.number_input("Max pages", min_value=1, max_value=2000, value=50)

        prefix = st.text_input(
            "URL prefix filter *",
            value=root_url,
            placeholder="https://docs.example.com/guide/",
            help="Only follow links that start with this prefix. Prevents the crawler from wandering to unrelated pages.",
        )
        label  = st.text_input("Source label *", placeholder="e.g. My Product Docs v2")

        with st.expander("🔐 Authenticated / internal site options"):
            st.markdown(
                "For sites behind a login, paste your browser session cookies as JSON. "
                "Get them from DevTools → Application → Cookies."
            )
            cookie_json = st.text_area(
                "Session cookies (JSON)",
                placeholder='{"session_id": "abc123", "auth_token": "xyz"}',
                height=80,
            )
            extra_header = st.text_input(
                "Extra request header",
                placeholder="Authorization: Bearer <token>",
                help="Format: Header-Name: value",
            )

        if st.button("🚀 Start crawl", type="primary", key="crawl_btn"):
            errors = []
            if not root_url.startswith("http"):
                errors.append("Starting URL must begin with http:// or https://")
            if not prefix:
                errors.append("URL prefix filter is required")
            if not label.strip():
                errors.append("Source label is required")

            if errors:
                for e in errors:
                    st.error(e)
            else:
                cookies = None
                if cookie_json.strip():
                    try:
                        cookies = json.loads(cookie_json.strip())
                    except Exception:
                        st.error("Cookie JSON is invalid — check the format")
                        st.stop()

                headers = {}
                if extra_header.strip() and ":" in extra_header:
                    k, _, v = extra_header.partition(":")
                    headers[k.strip()] = v.strip()

                from ingestion.scraper import WebScraper
                from ingestion.pipeline import IngestionPipeline

                prog = st.progress(0, text="Initialising crawler…")
                with st.spinner(f"Crawling up to {max_pages} pages from `{root_url}` …"):
                    scraper = WebScraper(
                        root_url=root_url,
                        url_prefix=prefix,
                        source_label=label.strip(),
                        session_cookies=cookies,
                        extra_headers=headers or None,
                        max_pages=int(max_pages),
                    )
                    pages = scraper.scrape()
                    prog.progress(60, text=f"Fetched {len(pages)} pages — embedding & storing…")

                    pipeline = IngestionPipeline()
                    n = pipeline.ingest(pages)
                    prog.progress(100, text="Done!")

                st.success(f"✅ Stored **{n} chunks** from **{len(pages)} pages** under source `{label}`")
                reload()

    # ── Tab 2: File upload ────────────────────────────────────────────────────

    with tab_file:
        st.subheader("Upload PDF, Markdown, or text files")

        st.markdown("""
**Steps:**
1. Drag and drop files (or click Browse)
2. Give this batch a source label
3. Click **Ingest files**

Supported formats: `.pdf` `.md` `.txt` `.docx`
""")

        uploaded = st.file_uploader(
            "Choose files",
            accept_multiple_files=True,
            type=["pdf", "md", "txt", "mdx", "docx", "rst"],
        )
        file_label = st.text_input("Source label *", placeholder="e.g. Internal Runbooks", key="file_label")

        if st.button("📤 Ingest files", type="primary", disabled=not uploaded):
            if not file_label.strip():
                st.error("Source label is required")
            else:
                from ingestion.loaders import load_uploaded_bytes
                from ingestion.pipeline import IngestionPipeline
                pipeline = IngestionPipeline()
                all_pages = []
                for f in uploaded:
                    pages = load_uploaded_bytes(f.name, f.read(), source_label=file_label.strip())
                    all_pages.extend(pages)
                    st.write(f"  Loaded `{f.name}` → {len(pages)} page(s)")

                n = pipeline.ingest(all_pages)
                st.success(f"✅ Stored **{n} chunks** from **{len(all_pages)} page(s)** under `{file_label}`")
                reload()

    # ── Tab 3: Local folder ───────────────────────────────────────────────────

    with tab_dir:
        st.subheader("Ingest a local folder of files")

        st.markdown("""
**Steps:**
1. Enter the full path to the folder on this machine
2. Give it a source label
3. Click **Ingest folder**

All `.pdf`, `.md`, `.txt`, `.docx` files are loaded recursively.
""")

        dir_path   = st.text_input("Folder path *", placeholder="/Users/you/Documents/my-docs")
        dir_label  = st.text_input("Source label *", placeholder="e.g. Company Wiki Export", key="dir_label")

        if st.button("📁 Ingest folder", type="primary"):
            if not dir_path or not os.path.isdir(dir_path):
                st.error("Path does not exist or is not a directory")
            elif not dir_label.strip():
                st.error("Source label is required")
            else:
                from ingestion.loaders import load_directory
                from ingestion.pipeline import IngestionPipeline
                with st.spinner("Loading files…"):
                    pages = load_directory(dir_path, source_label=dir_label.strip())
                    n = IngestionPipeline().ingest(pages)
                st.success(f"✅ Stored **{n} chunks** from **{len(pages)} file(s)** under `{dir_label}`")
                reload()

    # ── Current sources table ─────────────────────────────────────────────────

    st.divider()
    st.subheader("Current knowledge base")

    sources = store.sources()
    if not sources:
        st.info("No sources indexed yet. Add documents above to get started.")
    else:
        for src in sources:
            col1, col2 = st.columns([5, 1])
            col1.markdown(f"**{src}**")
            if col2.button("🗑 Delete", key=f"del_{src}"):
                store.delete_source(src)
                st.success(f"Deleted `{src}`")
                reload()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SETTINGS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "⚙️ Settings":

    st.title("⚙️ Settings")

    import config as cfg

    st.subheader("API Keys")
    st.markdown(
        "Keys are read from your `.env` file. You can also set them as environment variables "
        "before starting the app. Changes here only apply to the current session."
    )

    anthropic_key = st.text_input("Anthropic API Key", value=cfg.ANTHROPIC_API_KEY,
                                   type="password", help="Required if LLM provider = Claude")
    openai_key    = st.text_input("OpenAI API Key", value=cfg.OPENAI_API_KEY,
                                   type="password", help="Required if LLM or embedding provider = OpenAI")

    st.subheader("Embedding")
    embed_provider = st.selectbox(
        "Embedding provider",
        ["onnx", "openai"],
        index=0 if cfg.EMBEDDING_PROVIDER == "onnx" else 1,
        help="ONNX runs locally (free). OpenAI requires an API key and is billed per token.",
    )
    st.caption(
        "**ONNX** — `all-MiniLM-L6-v2`, 384-dim, runs on CPU, no API key needed.  \n"
        "**OpenAI** — `text-embedding-3-small`, 1536-dim, better recall on large corpora, billed."
    )

    st.subheader("LLM")
    llm_provider = st.selectbox("LLM provider", ["claude", "openai"],
                                 index=0 if cfg.LLM_PROVIDER == "claude" else 1)
    if llm_provider == "claude":
        llm_model = st.selectbox("Claude model",
            ["claude-sonnet-4-6", "claude-opus-4-7", "claude-haiku-4-5-20251001"],
            index=0)
    else:
        llm_model = st.selectbox("OpenAI model", ["gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"], index=1)

    st.subheader("Retrieval")
    top_k      = st.slider("Top K chunks retrieved", 1, 20, cfg.TOP_K)
    chunk_size = st.number_input("Chunk size (words)", 100, 2000, cfg.CHUNK_SIZE)
    overlap    = st.number_input("Chunk overlap (words)", 0, 200, cfg.CHUNK_OVERLAP)

    if st.button("💾 Apply to session", type="primary"):
        os.environ["ANTHROPIC_API_KEY"]  = anthropic_key
        os.environ["OPENAI_API_KEY"]     = openai_key
        os.environ["EMBEDDING_PROVIDER"] = embed_provider
        os.environ["LLM_PROVIDER"]       = llm_provider
        os.environ["LLM_MODEL"]          = llm_model
        os.environ["TOP_K"]              = str(top_k)
        os.environ["CHUNK_SIZE"]         = str(chunk_size)
        os.environ["CHUNK_OVERLAP"]      = str(overlap)

        import importlib
        importlib.reload(cfg)
        st.cache_resource.clear()
        st.success("Settings applied. Restart the app to pick up embedding-provider changes.")

    st.divider()
    st.subheader("Vector store stats")
    s = store.stats()
    st.json(s)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: CHAT
# ══════════════════════════════════════════════════════════════════════════════

else:
    st.title("💬 Chat")

    # ── Source filter ──────────────────────────────────────────────────────────

    sources = store.sources()
    source_choice = st.selectbox(
        "Search within",
        ["All sources"] + sources,
        help="Restrict retrieval to a specific source, or search across everything.",
    )
    selected_source = None if source_choice == "All sources" else source_choice

    col_k, col_stream = st.columns([1, 1])
    top_k      = col_k.slider("Top K chunks", 1, 20, 5, key="chat_topk")
    streaming  = col_stream.toggle("Stream response", value=True)

    st.divider()

    # ── Empty state ────────────────────────────────────────────────────────────

    if stats["total_chunks"] == 0:
        st.info(
            "Your knowledge base is empty.  \n"
            "Go to **Manage Knowledge Base** and add some documents, then come back here to chat."
        )
        st.markdown("""
**What you can add:**
- 🌐 Any public documentation website (crawl by URL)
- 📄 PDF, Markdown, or text files (upload directly)
- 📁 A local folder of documents

**How the bot answers:**
1. Your question is embedded → top-K matching chunks retrieved
2. Claude reads those chunks and writes an answer
3. Every claim is cited with a source link
""")
        st.stop()

    # ── Starter questions ──────────────────────────────────────────────────────

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if not st.session_state.messages:
        st.markdown("**Ask anything about your indexed documents. Some ideas:**")
        ideas = [
            "Give me a summary of the main topics covered",
            "What are the key steps described in these docs?",
            "What prerequisites are mentioned?",
            "List any warnings or important notes",
        ]
        cols = st.columns(2)
        for i, idea in enumerate(ideas):
            if cols[i % 2].button(idea, key=f"starter_{i}"):
                st.session_state["_prefill"] = idea
                st.rerun()

    # ── Render history ─────────────────────────────────────────────────────────

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                render_sources(msg["sources"])

    # ── Input ──────────────────────────────────────────────────────────────────

    question = st.chat_input("Ask a question…")
    if not question:
        question = st.session_state.pop("_prefill", None)

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            chunks = retriever.retrieve(question, top_k=top_k, source=selected_source)

            if streaming:
                from generation.generator import stream as gen_stream
                ph = st.empty()
                answer = ""
                for token in gen_stream(question, chunks):
                    answer += token
                    ph.markdown(answer + "▌")
                ph.markdown(answer)
            else:
                from generation.generator import generate
                with st.spinner("Thinking…"):
                    result = generate(question, chunks)
                answer = result["answer"]
                st.markdown(answer)

            sources = [
                {"title": c.title, "url": c.url, "section": c.section,
                 "score": c.score, "source": c.source}
                for c in chunks
            ]
            render_sources(sources)

        st.session_state.messages.append({
            "role": "assistant", "content": answer, "sources": sources
        })
