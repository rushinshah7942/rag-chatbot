"""
Answer generation with inline [Source N] citations.
Supports Claude (Anthropic) and OpenAI.
"""

from typing import Generator

import config
from retrieval.retriever import Chunk

_SYSTEM = """You are a precise, helpful assistant that answers questions using only the provided documentation excerpts.

Rules:
1. Cite sources inline using [Source N] where N is the excerpt number.
2. End your response with a "## Sources" section listing each cited source as: [N] Title — URL
3. If the excerpts don't have enough information, say so clearly rather than guessing.
4. Be concise. Use bullet points for multi-step processes."""


def _context(chunks: list[Chunk]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(
            f"[Source {i}] {c.title or c.url}\nURL: {c.url}\nSection: {c.section}\n---\n{c.text}"
        )
    return "\n\n".join(parts)


def _user_message(question: str, chunks: list[Chunk]) -> str:
    return (
        f"Documentation excerpts:\n\n{_context(chunks)}"
        f"\n\n---\nQuestion: {question}"
        f"\n\nAnswer using the excerpts above, citing sources inline as [Source N]."
    )


def _no_docs_reply() -> dict:
    return {
        "answer": (
            "No documents are indexed yet. "
            "Go to the **Manage Knowledge Base** tab and add URLs or upload files first."
        ),
        "sources": [],
    }


# ── Claude ───────────────────────────────────────────────────────────────────

def _claude_client():
    import anthropic
    return anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)


def _openai_client():
    from openai import OpenAI
    return OpenAI(api_key=config.OPENAI_API_KEY)


def generate(question: str, chunks: list[Chunk]) -> dict:
    if not chunks:
        return _no_docs_reply()

    msg = _user_message(question, chunks)

    if config.LLM_PROVIDER == "openai":
        client = _openai_client()
        resp = client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[{"role": "system", "content": _SYSTEM}, {"role": "user", "content": msg}],
            max_tokens=1500,
        )
        answer = resp.choices[0].message.content
    else:
        client = _claude_client()
        resp = client.messages.create(
            model=config.CLAUDE_MODEL,
            max_tokens=1500,
            system=_SYSTEM,
            messages=[{"role": "user", "content": msg}],
        )
        answer = resp.content[0].text

    return {
        "answer":  answer,
        "sources": [{"title": c.title, "url": c.url, "section": c.section, "score": c.score, "source": c.source} for c in chunks],
    }


def stream(question: str, chunks: list[Chunk]) -> Generator[str, None, None]:
    if not chunks:
        yield _no_docs_reply()["answer"]
        return

    msg = _user_message(question, chunks)

    if config.LLM_PROVIDER == "openai":
        client = _openai_client()
        for event in client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[{"role": "system", "content": _SYSTEM}, {"role": "user", "content": msg}],
            max_tokens=1500,
            stream=True,
        ):
            delta = event.choices[0].delta.content
            if delta:
                yield delta
    else:
        import anthropic
        client = _claude_client()
        with client.messages.stream(
            model=config.CLAUDE_MODEL,
            max_tokens=1500,
            system=_SYSTEM,
            messages=[{"role": "user", "content": msg}],
        ) as s:
            yield from s.text_stream
