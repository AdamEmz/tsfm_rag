import sqlite3
from pathlib import Path

SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS papers (
  id INTEGER PRIMARY KEY AUTOINCREMENT,

  -- Identifiants
  source TEXT NOT NULL,                      -- "arxiv" 
  source_id TEXT NOT NULL,                   -- arXiv id (2310.12345v2)
  doi TEXT,
  title TEXT NOT NULL,
  title_norm TEXT NOT NULL,                  
  url TEXT,
  pdf_url TEXT,

  -- Contenu
  abstract TEXT,
  authors_json TEXT,
  primary_category TEXT,

  -- Dates
  published TEXT,
  updated TEXT,

  -- PDF local
  pdf_path TEXT,
  pdf_downloaded INTEGER NOT NULL DEFAULT 0,
  pdf_sha256 TEXT,

  -- Audit
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  last_seen_at TEXT NOT NULL DEFAULT (datetime('now')),

  UNIQUE(source, source_id)
);

CREATE INDEX IF NOT EXISTS idx_papers_doi ON papers(doi);
CREATE INDEX IF NOT EXISTS idx_papers_title_norm ON papers(title_norm);
"""

def get_conn(db_path: str | Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn

def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()
