import sqlite3
import time
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig

from tsfm_bot.db import get_conn, init_db
from tsfm_bot.db_ops import upsert_papers
from tsfm_bot.collectors.arxiv import fetch_arxiv
from tsfm_bot.collectors.zotero import fetch_zotero
from tsfm_bot.download import download_pdf, safe_filename


def download_missing_pdfs(
    conn: sqlite3.Connection,
    data_dir: Path,
    source: str,
    limit: int = 50,
):
    cur = conn.cursor()
    cur.execute(
        """
      SELECT id, source_id, pdf_url
      FROM papers
      WHERE source = ? AND pdf_url IS NOT NULL AND pdf_downloaded = 0
      ORDER BY published DESC
      LIMIT ?
    """,
        (source, limit),
    )
    rows = cur.fetchall()

    downloaded = 0
    for pid, source_id, pdf_url in rows:
        out_path = data_dir / "raw" / source / f"{safe_filename(source_id)}.pdf"
        ok, sha, err = download_pdf(pdf_url, out_path)
        if ok:
            cur.execute(
                """
            UPDATE papers
            SET pdf_downloaded=1, pdf_path=?, pdf_sha256=?
            WHERE id=?
            """,
                (str(out_path), sha, pid),
            )
            downloaded += 1
        else:
            # Keep state at 0 to allow retry in future runs.
            cur.execute(
                """
            UPDATE papers
            SET pdf_downloaded=0
            WHERE id=?
            """,
                (pid,),
            )
            print(f"[WARN] PDF download failed for {source}:{source_id} -> {pdf_url} | {err}")

    conn.commit()
    return downloaded


def _cfg_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() == "null":
        return None
    return text


def _resolve_data_root(raw_dir: str) -> Path:
    raw_path = Path(raw_dir)
    # download_missing_pdfs expects a root directory and appends /raw/{source}.
    if raw_path.name.lower() == "raw":
        return raw_path.parent
    return raw_path


def download_all_missing_pdfs(
    conn: sqlite3.Connection,
    data_dir: Path,
    source: str,
    batch_limit: int = 50,
    pause_between_batches_s: float = 2.0,
) -> int:
    total_downloaded = 0
    batch_num = 0

    while True:
        batch_num += 1
        downloaded = download_missing_pdfs(
            conn=conn,
            data_dir=data_dir,
            source=source,
            limit=batch_limit,
        )
        if downloaded == 0:
            break

        total_downloaded += downloaded
        print(
            f"Downloaded batch {batch_num}: {downloaded} PDFs "
            f"(total downloaded: {total_downloaded})"
        )

        # If we downloaded fewer than the batch size, we likely exhausted the queue.
        if downloaded < batch_limit:
            break

        if pause_between_batches_s > 0:
            time.sleep(pause_between_batches_s)

    return total_downloaded


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    conn = get_conn(str(cfg.paths.db_path))
    init_db(conn)

    source = str(cfg.sync.source).strip().lower()
    total = 0
    if source == "arxiv":
        query = _cfg_optional_str(cfg.sync.get("query"))
        if not query:
            raise ValueError("sync.query is required when sync.source=arxiv")
        papers = fetch_arxiv(query, max_items=int(cfg.sync.max_items))
        total += upsert_papers(conn, papers)
    elif source == "zotero":
        zotero_json = _cfg_optional_str(cfg.sync.get("zotero_json"))
        if not zotero_json:
            raise ValueError("sync.zotero_json is required when sync.source=zotero")
        papers = fetch_zotero(zotero_json)
        total += upsert_papers(conn, papers)
    else:
        raise ValueError("sync.source must be one of: arxiv, zotero")

    print(f"Upserted: {total} papers")

    # if bool(cfg.sync.download_pdfs) and source == "arxiv":
    if bool(cfg.sync.download_pdfs):
        data_dir = _resolve_data_root(str(cfg.paths.raw_dir))
        download_source = "arxiv" if source == "zotero" else source
        n = download_all_missing_pdfs(
            conn=conn,
            data_dir=data_dir,
            source=download_source,
            batch_limit=int(cfg.sync.download_limit),
            pause_between_batches_s=float(cfg.sync.get("download_pause_s", 5.0)),
        )
        print(f"Downloaded PDFs: {n}")

    conn.close()


if __name__ == "__main__":
    main()
