import json
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig

from tsfm_bot.rag.retrieve import read_json, run_retrieval


def _cfg_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() == "null":
        return None
    return int(text)


def _load_questions(input_path: Path) -> list[str]:
    """Load evaluation questions from a JSON file in one of the supported shapes."""
    with input_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    questions: list[str] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("question"), str):
            questions.append(payload["question"].strip())
        elif isinstance(payload.get("questions"), list):
            for item in payload["questions"]:
                if isinstance(item, str):
                    questions.append(item.strip())
                elif isinstance(item, dict) and isinstance(item.get("question"), str):
                    questions.append(item["question"].strip())
    elif isinstance(payload, list):
        for item in payload:
            if isinstance(item, str):
                questions.append(item.strip())
            elif isinstance(item, dict) and isinstance(item.get("question"), str):
                questions.append(item["question"].strip())

    return [q for q in questions if q]


def _resolve_retrieval_inputs(cfg: DictConfig) -> dict[str, Path | str]:
    meta = read_json(Path(str(cfg.paths.faiss_meta)))
    chunks_path = Path(
        str(
            cfg.paths.chunks
            or meta.get("embeddings_meta", {}).get("input_chunks_path")
            or "data/processed/chunks.jsonl"
        )
    )
    model_name = (
        str(cfg.embedder.model_name)
        or meta.get("embeddings_meta", {}).get("model_name")
        or "sentence-transformers/all-MiniLM-L6-v2"
    )
    return {
        "faiss_index_path": Path(str(meta["index_path"])),
        "mapping_path": Path(str(meta["mapping_path"])),
        "chunks_path": chunks_path,
        "model_name": model_name,
    }


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run retrieval on the evaluation question set and write the JSON results."""
    input_path = Path(str(cfg.eval.input_path))
    output_path = Path(str(cfg.eval.output_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    questions = _load_questions(input_path)
    if not questions:
        raise ValueError(f"No questions found in {input_path}")

    resolved = _resolve_retrieval_inputs(cfg)
    records = []
    for question in questions:
        results = run_retrieval(
            query=question,
            faiss_index_path=resolved["faiss_index_path"],
            mapping_path=resolved["mapping_path"],
            chunks_path=resolved["chunks_path"],
            model_name=str(resolved["model_name"]),
            top_k=int(cfg.eval.top_k),
            normalize_query=bool(cfg.retrieval.normalize_query),
            rerank=bool(cfg.eval.rerank),
            rerank_model_name=str(cfg.retrieval.rerank_model_name),
            rerank_candidate_k=(
                _cfg_optional_int(cfg.eval.get("rerank_candidate_k"))
                or int(cfg.retrieval.rerank_candidate_k)
            ),
        )
        records.append(
            {
                "question": question,
                "top_k": int(cfg.eval.top_k),
                "model_name": str(resolved["model_name"]),
                "rerank": bool(cfg.eval.rerank),
                "rerank_model_name": (
                    str(cfg.retrieval.rerank_model_name) if bool(cfg.eval.rerank) else None
                ),
                "rerank_candidate_k": (
                    _cfg_optional_int(cfg.eval.get("rerank_candidate_k")) if bool(cfg.eval.rerank) else None
                ),
                "results": results,
            }
        )

    payload: dict[str, Any]
    if len(records) == 1:
        payload = records[0]
    else:
        payload = {"items": records}

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"Eval | Questions={len(questions)} | Out={output_path}")


if __name__ == "__main__":
    main()
