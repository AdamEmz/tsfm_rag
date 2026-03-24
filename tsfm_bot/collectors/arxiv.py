import json
import time
import feedparser
from urllib.parse import quote_plus
from dateutil import parser as dateparser
from tsfm_bot.models import Paper

ARXIV_API = "http://export.arxiv.org/api/query"

def norm_title(t: str) -> str:
    return " ".join(t.lower().split())

def build_query_url(query: str, start: int = 0, max_results: int = 50) -> str:
    # arXiv: search_query supporte all:term + AND/OR
    # Exemple: all:time series AND all:foundation model
    params = (
        f"search_query={quote_plus(query)}"
        f"&start={start}"
        f"&max_results={max_results}"
        f"&sortBy=submittedDate"
        f"&sortOrder=descending"
    )
    return f"{ARXIV_API}?{params}"

def fetch_arxiv(query: str, max_items: int = 200, page_size: int = 50, polite_delay_s: float = 3.0):
    papers = []
    for start in range(0, max_items, page_size):
        url = build_query_url(query=query, start=start, max_results=min(page_size, max_items - start))
        feed = feedparser.parse(url)
        entries = getattr(feed, "entries", []) or []
        if not entries:
            break

        for e in entries:
            arxiv_id = e.get("id", "").split("/abs/")[-1].strip()
            title = (e.get("title") or "").replace("\n", " ").strip()
            abstract = (e.get("summary") or "").replace("\n", " ").strip()

            published = e.get("published")
            updated = e.get("updated")
            published = dateparser.parse(published).date().isoformat() if published else None
            updated = dateparser.parse(updated).date().isoformat() if updated else None

            authors = [a.get("name") for a in (e.get("authors") or []) if a.get("name")]
            primary_cat = None
            if "arxiv_primary_category" in e:
                primary_cat = e["arxiv_primary_category"].get("term")

            # PDF arXiv direct
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            url_abs = e.get("id")

            papers.append(Paper(
                source="arxiv",
                source_id=arxiv_id,
                title=title,
                title_norm=norm_title(title),
                abstract=abstract,
                authors_json=json.dumps(authors, ensure_ascii=False),
                published=published,
                updated=updated,
                primary_category=primary_cat,
                url=url_abs,
                pdf_url=pdf_url
            ))

        time.sleep(polite_delay_s)

    return papers
