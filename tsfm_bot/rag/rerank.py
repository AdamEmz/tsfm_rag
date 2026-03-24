from typing import Any


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    batch_size: int = 32,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """
    Re-rank FAISS candidates with a cross-encoder on (query, chunk_text) pairs.
    """
    if not candidates:
        return []

    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name, device="cpu")
    pairs = [(query, str(c.get("text", ""))) for c in candidates]
    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)

    rescored = []
    for c, s in zip(candidates, scores):
        row = dict(c)
        row["rerank_score"] = float(s)
        rescored.append(row)

    rescored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return rescored[:top_k]
