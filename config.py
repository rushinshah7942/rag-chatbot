import os
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")

# "openai" | "onnx"  (onnx = local, no key needed)
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "onnx")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

# "claude" | "openai"
LLM_PROVIDER   = os.getenv("LLM_PROVIDER", "claude")
CLAUDE_MODEL   = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
OPENAI_MODEL   = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME    = os.getenv("COLLECTION_NAME", "rag_docs")

CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE", "400"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))
TOP_K         = int(os.getenv("TOP_K", "5"))

SCRAPE_DELAY   = float(os.getenv("SCRAPE_DELAY", "0.5"))
SCRAPE_TIMEOUT = int(os.getenv("SCRAPE_TIMEOUT", "15"))
