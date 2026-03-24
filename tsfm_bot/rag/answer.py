import contextlib
import json
import os
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig

from tsfm_bot.llm.llama_cpp_client import generate_answer
from tsfm_bot.rag.prompt import build_rag_prompt
from tsfm_bot.rag.retrieve import (
    load_chunk_rows,
    read_json,
    run_retrieval,
)


def _load_dotenv(dotenv_path: str = ".env") -> None:
    """Load simple KEY=VALUE pairs from a local .env file."""
    path = Path(dotenv_path)
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _cfg_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() == "null":
        return None
    return text


def _init_runtime_env() -> None:
    """Load local env settings and quiet down noisy third-party libraries."""
    _load_dotenv()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


def _resolve_retrieval_inputs(
    faiss_meta_path: Path,
    faiss_index_path: str | None,
    mapping_path: str | None,
    chunks_path: str | None,
    model_name: str | None,
) -> dict[str, Any]:
    """Resolve retrieval file paths and encoder settings from CLI overrides or FAISS metadata."""
    meta = read_json(faiss_meta_path)
    resolved_chunks = Path(
        chunks_path
        or meta.get("embeddings_meta", {}).get("input_chunks_path")
        or "data/processed/chunks.jsonl"
    )
    return {
        "faiss_index_path": Path(faiss_index_path or meta["index_path"]),
        "mapping_path": Path(mapping_path or meta["mapping_path"]),
        "chunks_path": resolved_chunks,
        "model_name": (
            model_name
            or meta.get("embeddings_meta", {}).get("model_name")
            or "sentence-transformers/all-MiniLM-L6-v2"
        ),
    }


def _is_table_only(chunk_row: dict[str, Any]) -> bool:
    block_types = chunk_row.get("block_types_present") or []
    block_types = [str(x) for x in block_types]
    return bool(block_types) and all(bt == "table" for bt in block_types)


def _source_unique_key(item: dict[str, Any]) -> str:
    """Build a stable key to deduplicate chunks from the same article."""
    for field in ("paper_id", "source_id", "url", "title"):
        value = item.get(field)
        if value not in (None, ""):
            return f"{field}:{value}"
    return f"chunk_id:{item.get('chunk_id')}"


def answer_question(
    question: str,
    top_k: int = 5,
    faiss_meta: str = "data/index/faiss.meta.json",
    faiss_index: str | None = None,
    mapping: str | None = None,
    chunks: str | None = None,
    model_name: str | None = None,
    rerank: bool = True,
    rerank_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    rerank_candidate_k: int = 50,
    unique_sources: bool = True,
    drop_table_only_chunks: bool = True,
    llm_model_path: str | None = None,
    llm_provider: str | None = None,
    llm_hf_model: str | None = None,
    llm_max_tokens: int = 512,
    llm_temperature: float = 0.1,
    quiet_libs: bool = True,
) -> dict[str, Any]:
    """Retrieve evidence, build the prompt, generate an answer, and return the final payload."""
    _init_runtime_env()
    inputs = _resolve_retrieval_inputs(
        faiss_meta_path=Path(faiss_meta),
        faiss_index_path=faiss_index,
        mapping_path=mapping,
        chunks_path=chunks,
        model_name=model_name,
    )
    
    prefilter_top_k = max(top_k * (8 if unique_sources else 3), top_k + 20)
    stream = open(os.devnull, "w", encoding="utf-8") if quiet_libs else None
    try:
        ctx = contextlib.ExitStack()
        with ctx:
            if quiet_libs and stream is not None:
                ctx.enter_context(contextlib.redirect_stdout(stream))
                ctx.enter_context(contextlib.redirect_stderr(stream))
            retrieved = run_retrieval(
                query=question,
                faiss_index_path=inputs["faiss_index_path"],
                mapping_path=inputs["mapping_path"],
                chunks_path=inputs["chunks_path"],
                model_name=inputs["model_name"],
                top_k=prefilter_top_k,
                rerank=rerank,
                rerank_model_name=rerank_model_name,
                rerank_candidate_k=max(rerank_candidate_k, prefilter_top_k),
            )
    finally:
        if stream is not None:
            stream.close()

    chunk_rows = load_chunk_rows(inputs["chunks_path"])
    filtered_chunks: list[dict[str, Any]] = []
    seen_source_keys: set[str] = set()
    for item in retrieved:
        chunk_id = item.get("chunk_id")
        chunk_row = chunk_rows.get(chunk_id, {})
        if not chunk_row:
            continue
        if drop_table_only_chunks and _is_table_only(chunk_row):
            continue
        source_key = _source_unique_key(item)
        if unique_sources and source_key in seen_source_keys:
            continue
        filtered_chunks.append(
            {
                "chunk_id": chunk_id,
                "paper_id": item.get("paper_id"),
                "source_id": item.get("source_id"),
                "title": item.get("title"),
                "url": item.get("url"),
                "published": item.get("published"),
                "score": item.get("score"),
                "rerank_score": item.get("rerank_score"),
                "text": str(chunk_row.get("text") or "").strip(),
                "block_types_present": chunk_row.get("block_types_present"),
            }
        )
        seen_source_keys.add(source_key)
        if len(filtered_chunks) >= top_k:
            break

    prompt = build_rag_prompt(question=question, chunks=filtered_chunks)
    stream = open(os.devnull, "w", encoding="utf-8") if quiet_libs else None
    try:
        ctx = contextlib.ExitStack()
        with ctx:
            if quiet_libs and stream is not None:
                ctx.enter_context(contextlib.redirect_stdout(stream))
                ctx.enter_context(contextlib.redirect_stderr(stream))
            answer_text = generate_answer(
                prompt=prompt,
                model_path=llm_model_path,
                provider=llm_provider,
                hf_model=llm_hf_model,
                max_tokens=llm_max_tokens,
                temperature=llm_temperature,
            )
    finally:
        if stream is not None:
            stream.close()

    sources = []
    for i, src in enumerate(filtered_chunks, start=1):
        sources.append(
            {
                "index": i,
                "chunk_id": src.get("chunk_id"),
                "paper_id": src.get("paper_id"),
                "source_id": src.get("source_id"),
                "title": src.get("title"),
                "url": src.get("url"),
                "published": src.get("published"),
                "block_types_present": src.get("block_types_present"),
                "score": src.get("score"),
                "rerank_score": src.get("rerank_score"),
            }
        )

    return {"question": question, "answer": answer_text, "sources": sources}


@hydra.main(version_base="1.3", config_path="../../configs", config_name="ask")
def main(cfg: DictConfig) -> None:
    """Run the end-to-end RAG answer pipeline for one Hydra-configured question."""

    question = str(cfg.question).strip()
    if not question:
        raise ValueError("question must be a non-empty string.")

    ask_cfg = cfg.get("ask")
    faiss_index = _cfg_optional_str(ask_cfg.get("faiss_index")) if ask_cfg else None
    mapping = _cfg_optional_str(ask_cfg.get("mapping")) if ask_cfg else None
    chunks = _cfg_optional_str(ask_cfg.get("chunks")) if ask_cfg else None
    model_name = _cfg_optional_str(ask_cfg.get("model_name")) if ask_cfg else None
    ask_llm_model_path = _cfg_optional_str(ask_cfg.get("llm_model_path")) if ask_cfg else None

    llm_provider = _cfg_optional_str(cfg.llm.get("provider"))
    llm_hf_model = _cfg_optional_str(cfg.llm.get("hf_model"))
    llm_model_path = ask_llm_model_path or _cfg_optional_str(cfg.llm.get("model_path"))

    result = answer_question(
        question=question,
        top_k=int(cfg.retrieval.top_k),
        faiss_meta=str(cfg.paths.faiss_meta),
        faiss_index=faiss_index,
        mapping=mapping,
        chunks=chunks,
        model_name=model_name,
        rerank=bool(cfg.retrieval.rerank),
        rerank_model_name=str(cfg.retrieval.rerank_model_name),
        rerank_candidate_k=int(cfg.retrieval.rerank_candidate_k),
        unique_sources=bool(cfg.retrieval.unique_sources),
        drop_table_only_chunks=bool(cfg.retrieval.drop_table_only_chunks),
        llm_model_path=llm_model_path,
        llm_provider=llm_provider,
        llm_hf_model=llm_hf_model,
        llm_max_tokens=int(cfg.llm.max_tokens),
        llm_temperature=float(cfg.llm.temperature),
        quiet_libs=bool(cfg.runtime.quiet_libs),
    )

    print(result["answer"])

    if bool(cfg.runtime.get("print_sources", True)):
        print("\nSources:")
        for src in result["sources"]:
            print(f"- [{src['index']}] {src['title']} | {src['url']}")

    json_out = _cfg_optional_str(cfg.runtime.get("json_out"))
    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
