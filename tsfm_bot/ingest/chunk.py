from datetime import datetime, timezone
import json
import re
import unicodedata
from pathlib import Path

import hydra
from omegaconf import DictConfig

SCHEMA_VERSION = "1.1.0"
REQUIRED_FIELDS = ("paper_id", "source_id", "title", "url", "published", "text")
REFERENCE_HEADINGS = {
    "references",
    "reference",
    "bibliography",
    "bibliographie",
    "references and notes",
    "notes and references",
    "bibliographical references",
    "references citees",
}


def normalize_text_preserve_structure(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_for_compare(text: str) -> str:
    s = unicodedata.normalize("NFKD", text)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def is_references_heading(text: str) -> bool:
    normalized = normalize_for_compare(text)
    normalized = re.sub(r"^\d+(?:\s*\.\s*|(?:\.\d+)*\s+)", "", normalized).strip()
    return normalized in REFERENCE_HEADINGS


def split_part_on_reference_heading(part: str) -> list[str]:
    """
    Split a block when a reference heading appears inside it, including cases like:
      "7. REFERENCES\n[1] First citation ..."

    PDF extraction often keeps the heading and the first bibliography lines in the
    same block, so we isolate the heading and the trailing references explicitly.
    """
    lines = part.split("\n")
    if len(lines) <= 1:
        return [part]

    pieces: list[str] = []
    current: list[str] = []

    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if line and is_references_heading(line):
            if current:
                previous = "\n".join(current).strip()
                if previous:
                    pieces.append(previous)
            pieces.append(line)

            trailing = "\n".join(lines[idx + 1 :]).strip()
            if trailing:
                pieces.append(trailing)
            return pieces
        current.append(raw_line)

    trailing = "\n".join(current).strip()
    if trailing:
        pieces.append(trailing)

    return pieces or [part]


def looks_like_section_heading(block_text: str) -> bool:
    lines = [ln.strip() for ln in block_text.split("\n") if ln.strip()]
    if len(lines) != 1:
        return False
    line = lines[0]
    if len(line) > 120:
        return False
    if re.search(r"[.!?]$", line):
        return False
    if len(line.split()) > 12:
        return False
    return bool(re.match(r"^(?:\d+(?:\.\d+)*\.?\s+)?[A-Za-z].*", line))


def is_table_like_block(text: str) -> bool:
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if len(lines) < 2:
        return False

    pipe_lines = sum("|" in ln for ln in lines)
    tab_lines = sum("\t" in ln for ln in lines)
    aligned_lines = sum(bool(re.search(r"\S\s{2,}\S", ln)) for ln in lines)

    joined = "\n".join(lines)
    num_chars = sum(ch.isdigit() for ch in joined)
    alpha_num = sum(ch.isalnum() for ch in joined)
    digit_density = (num_chars / alpha_num) if alpha_num else 0.0

    return (pipe_lines >= 2) or (tab_lines >= 2) or (aligned_lines >= 3 and digit_density >= 0.2)


def split_into_blocks(text: str) -> list[dict]:
    text = normalize_text_preserve_structure(text)
    if not text:
        return []

    raw_parts = re.split(r"\n{2,}", text)
    parts: list[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        parts.extend(split_part_on_reference_heading(part))

    blocks = []
    cursor = 0
    for part in parts:
        block_text = part.strip()
        if not block_text:
            continue
        pos = text.find(block_text, cursor)
        if pos == -1:
            pos = cursor
        start = pos
        end = pos + len(block_text)
        cursor = end

        block_type = "table" if is_table_like_block(block_text) else "paragraph"
        if looks_like_section_heading(block_text):
            block_type = "heading"
        blocks.append({"text": block_text, "start": start, "end": end, "type": block_type})
    return blocks


def split_large_text_block(block: dict, max_chars: int) -> list[dict]:
    text = block["text"]
    if len(text) <= max_chars:
        return [block]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    out = []
    cur = ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        candidate = s if not cur else f"{cur} {s}"
        if len(candidate) <= max_chars:
            cur = candidate
            continue

        if cur:
            out.append({"text": cur, "start": block["start"], "end": block["end"], "type": block["type"]})
            cur = s
        else:
            for i in range(0, len(s), max_chars):
                piece = s[i : i + max_chars].strip()
                if piece:
                    out.append({"text": piece, "start": block["start"], "end": block["end"], "type": block["type"]})
            cur = ""

    if cur:
        out.append({"text": cur, "start": block["start"], "end": block["end"], "type": block["type"]})
    return out


def split_large_table_block(block: dict, max_chars: int) -> list[dict]:
    text = block["text"]
    if len(text) <= max_chars:
        return [block]

    lines = [ln.rstrip() for ln in text.split("\n") if ln.strip()]
    if not lines:
        return []
    header = lines[0]
    rows = lines[1:] if len(lines) > 1 else []

    if not rows:
        return split_large_text_block(block, max_chars=max_chars)

    out = []
    cur_rows = []
    cur_text = header
    for row in rows:
        candidate = f"{header}\n" + "\n".join(cur_rows + [row])
        if len(candidate) <= max_chars:
            cur_rows.append(row)
            cur_text = candidate
            continue

        if cur_rows:
            out.append({"text": cur_text, "start": block["start"], "end": block["end"], "type": "table"})
            cur_rows = [row]
            cur_text = f"{header}\n{row}"
        else:
            row_chunks = [row[i : i + max_chars] for i in range(0, len(row), max_chars)]
            for rc in row_chunks:
                piece = f"{header}\n{rc}".strip()
                out.append({"text": piece, "start": block["start"], "end": block["end"], "type": "table"})
            cur_rows = []
            cur_text = header

    if cur_rows:
        out.append({"text": cur_text, "start": block["start"], "end": block["end"], "type": "table"})
    return out


def split_oversized_block(block: dict, max_chars: int) -> list[dict]:
    if len(block["text"]) <= max_chars:
        return [block]
    if block["type"] == "table":
        return split_large_table_block(block, max_chars=max_chars)
    return split_large_text_block(block, max_chars=max_chars)


def with_section_metadata(blocks: list[dict]) -> list[dict]:
    """Keep blocks until the references section and drop the trailing bibliography."""
    out = []

    for b in blocks:
        if b["type"] == "heading":
            heading = b["text"].strip()
            if is_references_heading(heading):
                break

        out.append(dict(b))
    return out


def block_len(block: dict) -> int:
    return len(block["text"])


def pack_blocks_into_chunks(blocks: list[dict], chunk_size: int, overlap_char_budget: int) -> list[list[dict]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap_char_budget < 0:
        raise ValueError("overlap must be >= 0")

    chunks: list[list[dict]] = []
    i = 0
    while i < len(blocks):
        cur_blocks = []
        cur_len = 0
        j = i
        while j < len(blocks):
            b = blocks[j]
            b_len = block_len(b)
            extra = b_len if not cur_blocks else b_len + 2
            if cur_blocks and cur_len + extra > chunk_size:
                break
            if not cur_blocks and b_len > chunk_size:
                cur_blocks.append({"text": b["text"][:chunk_size], **{k: v for k, v in b.items() if k != "text"}})
                cur_len = len(cur_blocks[0]["text"])
                j += 1
                break
            cur_blocks.append(b)
            cur_len += extra
            j += 1

        if not cur_blocks:
            i += 1
            continue

        chunks.append(cur_blocks)

        if j >= len(blocks):
            break
        if overlap_char_budget == 0:
            i = j
            continue

        carry = []
        carry_len = 0
        for b in reversed(cur_blocks):
            bl = block_len(b) if not carry else block_len(b) + 2
            if carry and carry_len + bl > overlap_char_budget:
                break
            carry.append(b)
            carry_len += bl

        if not carry:
            i = j
        else:
            next_i = j - len(carry)
            i = next_i if next_i > i else i + 1

    return chunks


def chunk_record(
    record: dict,
    chunk_size: int,
    overlap: int,
    min_chunk_chars: int,
    seen_chunk_ids: set[str],
    strict: bool,
) -> list[dict]:
    text = normalize_text_preserve_structure(record.get("text", ""))
    if not text:
        return []

    paper_id = record.get("paper_id")
    source_id = record.get("source_id")
    title = record.get("title")
    url = record.get("url")
    published = record.get("published")

    base_blocks = split_into_blocks(text)
    expanded_blocks: list[dict] = []
    for b in base_blocks:
        expanded_blocks.extend(split_oversized_block(b, max_chars=chunk_size))
    blocks = with_section_metadata(expanded_blocks)

    packed = pack_blocks_into_chunks(blocks=blocks, chunk_size=chunk_size, overlap_char_budget=overlap)

    out = []
    for idx, block_group in enumerate(packed):
        chunk_text = "\n\n".join(b["text"] for b in block_group).strip()
        if len(chunk_text) < min_chunk_chars:
            continue

        chunk_id = f"{paper_id}_{idx:04d}"
        if chunk_id in seen_chunk_ids:
            msg = f"Duplicate chunk_id detected: {chunk_id}"
            if strict:
                raise ValueError(msg)
            suffix = 1
            candidate = f"{chunk_id}_{suffix}"
            while candidate in seen_chunk_ids:
                suffix += 1
                candidate = f"{chunk_id}_{suffix}"
            chunk_id = candidate
        seen_chunk_ids.add(chunk_id)

        block_types = sorted({b["type"] for b in block_group})
        char_start = min(int(b.get("start", 0)) for b in block_group)
        char_end = max(int(b.get("end", char_start)) for b in block_group)

        out.append(
            {
                "chunk_id": chunk_id,
                "paper_id": paper_id,
                "source_id": source_id,
                "title": title,
                "url": url,
                "published": published,
                "source": record.get("source"),
                "text_source": record.get("text_source"),
                "chunk_index": idx,
                "char_start": char_start,
                "char_end": char_end,
                "text": chunk_text,
                "block_types_present": block_types,
            }
        )
    return out


def validate_record(record: dict, strict: bool) -> bool:
    missing = [k for k in REQUIRED_FIELDS if record.get(k) in (None, "")]
    if not missing:
        return True
    if strict:
        raise ValueError(f"Missing required fields: {missing}")
    return False


def compute_length_stats(lengths: list[int]) -> dict:
    if not lengths:
        return {"count": 0, "min": 0, "max": 0, "avg": 0.0, "p50": 0, "p95": 0}

    ordered = sorted(lengths)
    count = len(ordered)

    def percentile(p: float) -> int:
        idx = int(round((count - 1) * p))
        return ordered[idx]

    return {
        "count": count,
        "min": ordered[0],
        "max": ordered[-1],
        "avg": round(sum(ordered) / count, 2),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
    }


def write_manifest(manifest_path: Path, manifest: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")


def build_chunks(
    in_path: Path,
    out_path: Path,
    chunk_size: int = 1200,
    overlap: int = 200,
    min_chunk_chars: int = 120,
    strict: bool = False,
    manifest_path: Path | None = None,
) -> dict:
    """Convert normalized paper texts into chunk records and a manifest summary."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_papers = 0
    n_invalid_records = 0
    n_chunks = 0
    n_papers_with_chunks = 0
    n_chunks_with_tables = 0
    chunk_lengths = []
    seen_chunk_ids: set[str] = set()

    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            n_papers += 1
            record = json.loads(line)
            if not validate_record(record, strict=strict):
                n_invalid_records += 1
                continue
            chunks = chunk_record(
                record=record,
                chunk_size=chunk_size,
                overlap=overlap,
                min_chunk_chars=min_chunk_chars,
                seen_chunk_ids=seen_chunk_ids,
                strict=strict,
            )
            if chunks:
                n_papers_with_chunks += 1
            for chunk in chunks:
                fout.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                n_chunks += 1
                chunk_lengths.append(len(chunk["text"]))
                if "table" in (chunk.get("block_types_present") or []):
                    n_chunks_with_tables += 1

    stats = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(in_path),
        "output_path": str(out_path),
        "parameters": {
            "chunk_size": chunk_size,
            "overlap": overlap,
            "min_chunk_chars": min_chunk_chars,
            "strict": strict,
        },
        "counts": {
            "papers_read": n_papers,
            "papers_with_chunks": n_papers_with_chunks,
            "invalid_records_skipped": n_invalid_records,
            "chunks_written": n_chunks,
            "chunks_with_tables": n_chunks_with_tables,
        },
        "chunk_text_length_chars": compute_length_stats(chunk_lengths),
        "required_fields": list(REQUIRED_FIELDS),
    }

    if manifest_path:
        write_manifest(manifest_path, stats)

    return stats


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run the chunking pipeline and write both chunks.jsonl and its manifest."""
    out_path = Path(str(cfg.paths.chunks))
    manifest_path = Path(str(cfg.paths.chunks_manifest))
    stats = build_chunks(
        in_path=Path(str(cfg.paths.papers_text)),
        out_path=out_path,
        chunk_size=int(cfg.chunking.chunk_size),
        overlap=int(cfg.chunking.overlap),
        min_chunk_chars=int(cfg.chunking.min_chunk_chars),
        strict=bool(cfg.chunking.strict),
        manifest_path=manifest_path,
    )

    print(
        f"PapersRead={stats['counts']['papers_read']} | PapersWithChunks={stats['counts']['papers_with_chunks']} | "
        f"Chunks={stats['counts']['chunks_written']} | TableChunks={stats['counts']['chunks_with_tables']} | "
        f"InvalidSkipped={stats['counts']['invalid_records_skipped']} | Out={stats['output_path']} | Manifest={manifest_path}"
    )


if __name__ == "__main__":
    main()
