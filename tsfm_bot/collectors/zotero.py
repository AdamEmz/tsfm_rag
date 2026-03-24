import json
import re
from pathlib import Path
from typing import Optional

from tsfm_bot.models import Paper


def norm_title(t: str) -> str:
    return " ".join((t or "").lower().split())


def extract_arxiv_id(item: dict) -> Optional[str]:
    """
    Principal case :
    - URL = http://arxiv.org/abs/2405.02358
    Fallback :
    - DOI = 10.48550/arXiv.2405.02358
    - number = arXiv:2405.02358
    - note = arXiv:2405.02358 [cs]
    """
    for field in ["URL", "DOI", "number", "note"]:
        value = item.get(field)
        if not value:
            continue

        m = re.search(r"(\d{4}\.\d{4,5}(?:v\d+)?)", str(value))
        if m:
            return m.group(1)

    return None


def parse_authors(author_list) -> str:
    names = []

    if isinstance(author_list, list):
        for author in author_list:
            if not isinstance(author, dict):
                continue

            given = (author.get("given") or "").strip()
            family = (author.get("family") or "").strip()

            if given and family:
                names.append(f"{given} {family}")
            elif family:
                names.append(family)
            elif given:
                names.append(given)

    return json.dumps(names, ensure_ascii=False)


def parse_issued_date(item: dict) -> Optional[str]:
    issued = item.get("issued")
    if not isinstance(issued, dict):
        return None

    date_parts = issued.get("date-parts")
    if not isinstance(date_parts, list) or not date_parts:
        return None

    parts = date_parts[0]
    if not isinstance(parts, list) or not parts:
        return None

    try:
        year = int(parts[0])

        if len(parts) >= 3:
            month = int(parts[1])
            day = int(parts[2])
            return f"{year:04d}-{month:02d}-{day:02d}"

        if len(parts) == 2:
            month = int(parts[1])
            return f"{year:04d}-{month:02d}-01"

        return f"{year:04d}-01-01"

    except (ValueError, TypeError):
        return None


def build_paper(item: dict) -> Optional[Paper]:
    arxiv_id = extract_arxiv_id(item)
    if not arxiv_id:
        return None

    title = (item.get("title") or "").strip()
    if not title:
        title = f"arXiv {arxiv_id}"

    return Paper(
        source="arxiv",
        source_id=arxiv_id,
        title=title,
        title_norm=norm_title(title),
        abstract=(item.get("abstract") or "").strip() or None,
        authors_json=parse_authors(item.get("author")),
        published=parse_issued_date(item),
        updated=None,
        doi=(item.get("DOI") or "").strip() or None,
        primary_category=None,
        url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}.pdf",
    )


def fetch_zotero(zotero_json_path: str | Path) -> list[Paper]:
    path = Path(zotero_json_path)

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Zotero JSON must be a list.")

    papers = []
    seen = set()

    for item in data:
        if not isinstance(item, dict):
            continue

        paper = build_paper(item)
        if paper is None:
            continue

        if paper.source_id in seen:
            continue

        seen.add(paper.source_id)
        papers.append(paper)

    return papers