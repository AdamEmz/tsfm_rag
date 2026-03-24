import sqlite3
from tsfm_bot.models import Paper

UPSERT_SQL = """
INSERT INTO papers (
  source, source_id, doi, title, title_norm, url, pdf_url,
  abstract, authors_json, primary_category,
  published, updated,
  last_seen_at
) VALUES (
  :source, :source_id, :doi, :title, :title_norm, :url, :pdf_url,
  :abstract, :authors_json, :primary_category,
  :published, :updated,
  datetime('now')
)
ON CONFLICT(source, source_id) DO UPDATE SET
  doi=COALESCE(excluded.doi, papers.doi),
  title=excluded.title,
  title_norm=excluded.title_norm,
  url=COALESCE(excluded.url, papers.url),
  pdf_url=COALESCE(excluded.pdf_url, papers.pdf_url),
  abstract=COALESCE(excluded.abstract, papers.abstract),
  authors_json=COALESCE(excluded.authors_json, papers.authors_json),
  primary_category=COALESCE(excluded.primary_category, papers.primary_category),
  published=COALESCE(excluded.published, papers.published),
  updated=COALESCE(excluded.updated, papers.updated),
  last_seen_at=datetime('now');
"""

def upsert_papers(conn: sqlite3.Connection, papers: list[Paper]) -> int:
    cur = conn.cursor()
    for p in papers:
        cur.execute(UPSERT_SQL, p.__dict__)
    conn.commit()
    return len(papers)
