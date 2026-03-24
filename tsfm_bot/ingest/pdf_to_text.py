# pdf_to_text.py
import json
import re
import sqlite3
from pathlib import Path
from typing import Optional

import hydra
from omegaconf import DictConfig

from tsfm_bot.download import safe_filename


def normalize_preserve_structure(text: str) -> str:
    """
    Keep document structure for downstream chunking:
    - preserve newlines/paragraph breaks,
    - normalize spaces/tabs inside lines,
    - collapse 3+ consecutive newlines to 2.
    """
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def sanitize_utf8(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    # Some PDFs contain invalid Unicode surrogates that cannot be written as UTF-8.
    return text.encode("utf-8", errors="replace").decode("utf-8")


def extract_with_pypdf(pdf_path: Path) -> Optional[str]:
    try:
        from pypdf import PdfReader  # type: ignore
    except Exception:
        return None

    try:
        reader = PdfReader(str(pdf_path))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        text = normalize_preserve_structure("\n\n".join(pages))
        return text or None
    except Exception:
        return None


def extract_with_pymupdf(pdf_path: Path) -> Optional[str]:
    try:
        import fitz  
    except Exception:
        return None

    try:
        with fitz.open(pdf_path) as doc:
            pages = [page.get_text("text") or "" for page in doc]
        text = normalize_preserve_structure("\n\n".join(pages))
        return text or None
    except Exception:
        return None


def extract_pdf_text(pdf_path: Path) -> Optional[str]:
    """Extract text from a PDF with pypdf first, then PyMuPDF as fallback."""
    if not pdf_path.exists():
        return None

    text = extract_with_pypdf(pdf_path)
    if text:
        return text

    text = extract_with_pymupdf(pdf_path)
    if text:
        return text

    return None


def resolve_pdf_path(raw_dir: Path, source: str, source_id: str, db_pdf_path: Optional[str]) -> Path:
    if db_pdf_path:
        return Path(db_pdf_path)
    return raw_dir / source / f"{safe_filename(source_id)}.pdf"


def fetch_papers_for_ingestion(conn: sqlite3.Connection, source: str, limit: Optional[int] = None):
    sql = """
      SELECT id, source, source_id, title, url, published, abstract, pdf_path
      FROM papers
      WHERE source = ?
      ORDER BY published DESC
    """
    params = [source]
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)

    cur = conn.cursor()
    cur.execute(sql, tuple(params))
    return cur.fetchall()


def ingest_pdf_texts(
    db_path: Path,
    raw_dir: Path,
    out_path: Path,
    source: str = "arxiv",
    min_pdf_chars: int = 300,
    limit: Optional[int] = None,
) -> dict:
    """Build the papers_text JSONL by preferring PDF text and falling back to abstracts."""
    conn = sqlite3.connect(db_path)
    rows = fetch_papers_for_ingestion(conn, source=source, limit=limit)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    from_pdf = 0
    from_abstract = 0
    skipped = 0

    with out_path.open("w", encoding="utf-8") as f:
        for paper_id, paper_source, source_id, title, url, published, abstract, db_pdf_path in rows:
            pdf_path = resolve_pdf_path(raw_dir, paper_source, source_id, db_pdf_path)
            pdf_text = extract_pdf_text(pdf_path)

            text_source = None
            text = None

            if pdf_text and len(pdf_text) >= min_pdf_chars:
                text_source = "pdf"
                text = pdf_text
                from_pdf += 1
            else:
                abstract_text = normalize_preserve_structure(abstract or "")
                if abstract_text:
                    text_source = "abstract"
                    text = abstract_text
                    from_abstract += 1

            if not text:
                skipped += 1
                continue

            record = {
                "paper_id": paper_id,
                "source": paper_source,
                "source_id": sanitize_utf8(source_id),
                "title": sanitize_utf8(title),
                "url": sanitize_utf8(url),
                "published": sanitize_utf8(published),
                "text_source": text_source,
                "text": sanitize_utf8(text),
                "pdf_path": sanitize_utf8(str(pdf_path)) if pdf_path.exists() else None,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    conn.close()
    return {
        "total_rows": len(rows),
        "written": written,
        "from_pdf": from_pdf,
        "from_abstract": from_abstract,
        "skipped": skipped,
        "out_path": str(out_path),
    }


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run PDF-to-text ingestion and write the normalized JSONL corpus."""
    limit = cfg.ingest.limit
    limit_value = None if limit is None else int(limit)
    stats = ingest_pdf_texts(
        db_path=Path(str(cfg.paths.db_path)),
        raw_dir=Path(str(cfg.paths.raw_dir)),
        out_path=Path(str(cfg.paths.papers_text)),
        source=str(cfg.ingest.source),
        min_pdf_chars=int(cfg.ingest.min_pdf_chars),
        limit=limit_value,
    )
    print(
        f"Processed={stats['total_rows']} | Written={stats['written']} | "
        f"PDF={stats['from_pdf']} | Abstract={stats['from_abstract']} | "
        f"Skipped={stats['skipped']} | Out={stats['out_path']}"
    )


if __name__ == "__main__":
    main()
