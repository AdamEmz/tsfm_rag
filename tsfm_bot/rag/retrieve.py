import json
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig

from tsfm_bot.rag.rerank import rerank_candidates


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_mapping(mapping_path: Path) -> list[dict]:
    rows = []
    for row in iter_jsonl(mapping_path):
        rows.append(row)
    return rows


def load_chunk_rows(chunks_path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in iter_jsonl(chunks_path):
        chunk_id = row.get("chunk_id")
        if chunk_id:
            out[chunk_id] = row
    return out


def trim_excerpt(text: str, max_chars: int = 1200) -> str:
    text = " ".join((text or "").split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def safe_console_text(text: str) -> str:
    # Windows cp1252 terminals can fail on some Unicode symbols.
    return text.encode("cp1252", errors="replace").decode("cp1252")


def _cfg_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() == "null":
        return None
    return text


def encode_query(query: str, model_name: str, normalize: bool = True) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    q = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    ).astype(np.float32, copy=False)
    return q


def run_retrieval(
    query: str,
    faiss_index_path: Path,
    mapping_path: Path,
    chunks_path: Path,
    model_name: str,
    top_k: int = 5,
    normalize_query: bool = True,
    rerank: bool = False,
    rerank_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    rerank_candidate_k: int = 50,
) -> list[dict]:
    """Retrieve top chunks from FAISS and optionally rerank them with a cross-encoder."""
    import faiss

    index = faiss.read_index(str(faiss_index_path))
    mapping = load_mapping(mapping_path)
    chunk_rows_by_id = load_chunk_rows(chunks_path)

    q = encode_query(query=query, model_name=model_name, normalize=normalize_query)
    faiss_k = max(top_k, rerank_candidate_k) if rerank else top_k
    scores, indices = index.search(q, faiss_k)

    candidates = []
    for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
        if idx < 0 or idx >= len(mapping):
            continue
        m = mapping[idx]
        chunk_id = m.get("chunk_id")
        chunk_row = chunk_rows_by_id.get(chunk_id, {})
        text = (chunk_row.get("text") or "").strip()
        candidates.append(
            {
                "score": float(score),
                "chunk_id": chunk_id,
                "paper_id": m.get("paper_id"),
                "source_id": m.get("source_id"),
                "title": m.get("title"),
                "url": m.get("url"),
                "published": m.get("published"),
                "text": text,
            }
        )

    if rerank:
        reranked = rerank_candidates(
            query=query,
            candidates=candidates[:rerank_candidate_k],
            model_name=rerank_model_name,
            top_k=top_k,
        )
        results = reranked
    else:
        results = candidates[:top_k]

    finalized = []
    for i, r in enumerate(results, start=1):
        row = dict(r)
        row["rank"] = i
        row["excerpt"] = trim_excerpt(row.get("text", ""))
        row.pop("text", None)
        finalized.append(row)
    return finalized


def print_results(query: str, results: list[dict]) -> None:
    print(f"Question: {safe_console_text(query)}")
    print(f"Top results: {len(results)}")
    print("-" * 80)
    for r in results:
        display_score = r.get("rerank_score", r.get("score"))
        print(f"[{r['rank']}] score={float(display_score):.4f} | chunk_id={r['chunk_id']}")
        print(f"Title: {safe_console_text(str(r['title']))}")
        print(f"URL:   {safe_console_text(str(r['url']))}")
        print(f"Text:  {safe_console_text(str(r['excerpt']))}")
        print("-" * 80)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="ask")
def main(cfg: DictConfig) -> None:
    """Run retrieval for one Hydra-configured question and print the ranked chunk hits."""
    question = str(cfg.question).strip()
    if not question:
        raise ValueError("question must be a non-empty string.")

    ask_cfg = cfg.get("ask")
    faiss_index = _cfg_optional_str(ask_cfg.get("faiss_index")) if ask_cfg else None
    mapping = _cfg_optional_str(ask_cfg.get("mapping")) if ask_cfg else None
    chunks = _cfg_optional_str(ask_cfg.get("chunks")) if ask_cfg else None
    model_name_override = _cfg_optional_str(ask_cfg.get("model_name")) if ask_cfg else None

    meta = read_json(Path(str(cfg.paths.faiss_meta)))

    faiss_index_path = Path(faiss_index or meta["index_path"])
    mapping_path = Path(mapping or meta["mapping_path"])
    chunks_path = Path(
        chunks
        or meta.get("embeddings_meta", {}).get("input_chunks_path")
        or "data/processed/chunks.jsonl"
    )
    model_name = (
        model_name_override
        or meta.get("embeddings_meta", {}).get("model_name")
        or "sentence-transformers/all-MiniLM-L6-v2"
    )

    results = run_retrieval(
        query=question,
        faiss_index_path=faiss_index_path,
        mapping_path=mapping_path,
        chunks_path=chunks_path,
        model_name=model_name,
        top_k=int(cfg.retrieval.top_k),
        normalize_query=bool(cfg.retrieval.normalize_query),
        rerank=bool(cfg.retrieval.rerank),
        rerank_model_name=str(cfg.retrieval.rerank_model_name),
        rerank_candidate_k=int(cfg.retrieval.rerank_candidate_k),
    )
    print_results(question, results)

    json_out = _cfg_optional_str(cfg.runtime.get("json_out"))
    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "question": question,
                    "top_k": int(cfg.retrieval.top_k),
                    "model_name": model_name,
                    "rerank": bool(cfg.retrieval.rerank),
                    "rerank_model_name": (
                        str(cfg.retrieval.rerank_model_name) if bool(cfg.retrieval.rerank) else None
                    ),
                    "rerank_candidate_k": (
                        int(cfg.retrieval.rerank_candidate_k) if bool(cfg.retrieval.rerank) else None
                    ),
                    "results": results,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
            f.write("\n")


if __name__ == "__main__":
    main()
