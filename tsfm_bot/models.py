from dataclasses import dataclass
from typing import Optional

@dataclass
class Paper:
    source: str
    source_id: str
    title: str
    title_norm: str
    abstract: Optional[str] = None
    authors_json: Optional[str] = None
    published: Optional[str] = None
    updated: Optional[str] = None
    doi: Optional[str] = None
    primary_category: Optional[str] = None
    url: Optional[str] = None
    pdf_url: Optional[str] = None
