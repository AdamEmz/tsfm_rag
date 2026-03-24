import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig


def read_optional_json(path: Path | None) -> dict | None:
    if not path or not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_2d_float32(x: np.ndarray) -> np.ndarray:
    if x.ndim != 2:
        raise ValueError(f"Embeddings must be a 2D matrix, got shape={x.shape}")
    if x.dtype != np.float32:
        x = x.astype(np.float32, copy=False)
    if x.shape[0] == 0:
        raise ValueError("Embeddings matrix is empty")
    return x


# Note : We can also use HNSW index here for faster approximate nearest neighbor search, but IndexFlat is simpler and exact. In our context with a few thousand chunks, IndexFlat should be sufficient to build than HNSW. If we had millions of chunks, we would want to switch to an approximate index like HNSW or IVF.
def build_faiss_index(embeddings: np.ndarray, metric: str = "ip"):
    import faiss

    dim = embeddings.shape[1]
    metric = metric.lower()
    if metric == "ip":
        index = faiss.IndexFlatIP(dim)
        metric_name = "ip"
    elif metric == "l2":
        index = faiss.IndexFlatL2(dim)
        metric_name = "l2"
    else:
        raise ValueError("metric must be one of: ip, l2")

    index.add(embeddings)
    return index, metric_name


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def create_and_save_index(
    embeddings_path: Path,
    index_out_path: Path,
    metadata_out_path: Path,
    metric: str = "ip", # Inner Product
    mapping_path: Path | None = None,
    embeddings_meta_path: Path | None = None,
) -> dict:
    """Create a FAISS index from saved embeddings and write its metadata sidecar."""
    import faiss

    x = np.load(embeddings_path)
    x = ensure_2d_float32(x)

    index, metric_name = build_faiss_index(x, metric=metric)

    index_out_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_out_path))

    embeddings_meta = read_optional_json(embeddings_meta_path)

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": "1.0.0",
        "index_path": str(index_out_path),
        "index_type": type(index).__name__,
        "metric": metric_name,
        "embeddings_path": str(embeddings_path),
        "mapping_path": str(mapping_path) if mapping_path else None,
        "embeddings_shape": [int(x.shape[0]), int(x.shape[1])],
        "dtype": str(x.dtype),
        "ntotal": int(index.ntotal),
        "dim": int(index.d),
        "is_trained": bool(index.is_trained),
        "embeddings_meta": embeddings_meta,
    }
    save_json(metadata_out_path, metadata)
    return metadata


def _cfg_optional_path(value: Any) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() == "null":
        return None
    return Path(text)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Build and persist the configured FAISS index from the embeddings matrix."""
    mapping_path = _cfg_optional_path(cfg.paths.get("mapping"))
    embeddings_meta_path = _cfg_optional_path(cfg.paths.get("embeddings_meta"))
    metadata = create_and_save_index(
        embeddings_path=Path(str(cfg.paths.embeddings)),
        index_out_path=Path(str(cfg.paths.faiss_index)),
        metadata_out_path=Path(str(cfg.paths.faiss_meta)),
        metric=str(cfg.index.metric),
        mapping_path=mapping_path,
        embeddings_meta_path=embeddings_meta_path,
    )
    print(
        f"IndexOut={metadata['index_path']} | MetaOut={cfg.paths.faiss_meta} | "
        f"Type={metadata['index_type']} | Metric={metadata['metric']} | "
        f"N={metadata['ntotal']} | Dim={metadata['dim']}"
    )


if __name__ == "__main__":
    main()
