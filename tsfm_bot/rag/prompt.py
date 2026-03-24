from typing import Any


def format_context(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks for prompt injection."""
    lines: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        title = str(chunk.get("title") or "Unknown title")
        url = str(chunk.get("url") or "Unknown URL")
        chunk_id = str(chunk.get("chunk_id") or "unknown_chunk")
        text = str(chunk.get("text") or "").strip()
        lines.append(f"[{i}] title: {title}")
        lines.append(f"[{i}] url: {url}")
        lines.append(f"[{i}] chunk_id: {chunk_id}")
        lines.append(f"[{i}] text: {text}")
        lines.append("")
    return "\n".join(lines).strip()


def build_rag_prompt(question: str, chunks: list[dict[str, Any]]) -> str:
    """Build a strict RAG prompt from question and retrieved context."""
    context = format_context(chunks)
    return (
        "You are a scientific assistant specialized in time series forecasting.\n"
        "Answer ONLY from the provided sources.\n"
        "If the sources are insufficient, say clearly what is missing and do not invent facts.\n"
        "Keep the answer concise and factual.\n"
        "Do not generate numeric references like [1], [12], [107].\n"
        f"Question:\n{question}\n\n"
        f"Sources:\n{context}\n\n"
        "Final answer:"
    )
