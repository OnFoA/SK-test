from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class Paper:
    """Normalized paper metadata used by the app."""

    id: str
    title: str
    abstract: str = ""
    year: Optional[int] = None
    authors: List[str] = field(default_factory=list)
    venue: str = ""
    doi: str = ""
    url: str = ""
    pdf_url: str = ""
    citation_count: int = 0
    source: str = ""
    fields: List[str] = field(default_factory=list)
    topics: List[str] = field(default_factory=list)
    references: List[str] = field(default_factory=list)
    paper_type: str = "Core Paper"
    relevance_score: float = 0.0
    method_family: str = "Other"
    keywords: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Paper":
        return cls(**data)
