import json
from datetime import datetime, timezone
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_chunks(chunks_path: Path, text_field: str = "text", limit: int | None = None):
    """Load chunk texts plus retrieval metadata from the chunk JSONL file."""
    texts: list[str] = []
    mapping: list[dict] = []

    for i, row in enumerate(iter_jsonl(chunks_path)):
        if limit is not None and i >= limit:
            break

        text = (row.get(text_field) or "").strip()
        chunk_id = row.get("chunk_id")
        if not text or not chunk_id:
            continue

        texts.append(text)
        mapping.append(
            {
                "row_id": len(mapping),
                "chunk_id": chunk_id,
                "paper_id": row.get("paper_id"),
                "source_id": row.get("source_id"),
                "title": row.get("title"),
                "url": row.get("url"),
                "published": row.get("published"),
                "chunk_index": row.get("chunk_index"),
                "char_start": row.get("char_start"),
                "char_end": row.get("char_end"),
            }
        )

    return texts, mapping


def build_embeddings(
    chunks_path: Path,
    out_embeddings_path: Path,
    out_mapping_path: Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 64,
    normalize_embeddings: bool = True,
    text_field: str = "text",
    limit: int | None = None,
    out_meta_path: Path | None = None,
) -> dict:
    """Encode chunk texts, save embeddings/mapping files, and emit build metadata."""
    from sentence_transformers import SentenceTransformer

    texts, mapping = load_chunks(chunks_path=chunks_path, text_field=text_field, limit=limit)
    if not texts:
        raise ValueError(f"No valid chunks found in {chunks_path}")

    model = SentenceTransformer(model_name, device="cpu")
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=normalize_embeddings,
        convert_to_numpy=True,
    ).astype(np.float32, copy=False)

    out_embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    out_mapping_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_embeddings_path, vectors)

    with out_mapping_path.open("w", encoding="utf-8") as f:
        for row in mapping:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_chunks_path": str(chunks_path),
        "output_embeddings_path": str(out_embeddings_path),
        "output_mapping_path": str(out_mapping_path),
        "model_name": model_name,
        "batch_size": batch_size,
        "normalize_embeddings": normalize_embeddings,
        "n_chunks": len(mapping),
        "embedding_dim": int(vectors.shape[1]),
        "dtype": str(vectors.dtype),
        "text_field": text_field,
        "limit": limit,
    }

    if out_meta_path:
        out_meta_path.parent.mkdir(parents=True, exist_ok=True)
        with out_meta_path.open("w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
            f.write("\n")

    return stats


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Build sentence-transformer embeddings for the chunk corpus."""
    limit = cfg.embedder.limit
    limit_value = None if limit is None else int(limit)
    stats = build_embeddings(
        chunks_path=Path(str(cfg.paths.chunks)),
        out_embeddings_path=Path(str(cfg.paths.embeddings)),
        out_mapping_path=Path(str(cfg.paths.mapping)),
        model_name=str(cfg.embedder.model_name),
        batch_size=int(cfg.embedder.batch_size),
        normalize_embeddings=bool(cfg.embedder.normalize_embeddings),
        text_field=str(cfg.embedder.text_field),
        limit=limit_value,
        out_meta_path=Path(str(cfg.paths.embeddings_meta)),
    )
    print(
        f"Chunks={stats['n_chunks']} | Dim={stats['embedding_dim']} | "
        f"EmbeddingsOut={stats['output_embeddings_path']} | MappingOut={stats['output_mapping_path']} | "
        f"MetaOut={cfg.paths.embeddings_meta}"
    )


if __name__ == "__main__":
    main()
