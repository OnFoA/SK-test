from __future__ import annotations

import hashlib
import time
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Dict, Iterable, List, Optional, Tuple

import requests

from .models import Paper
from .text_utils import clean_text, make_slug

DEFAULT_TIMEOUT = 18
USER_AGENT = "ResearchNavigatorAgent/1.0 (academic-literature-review-demo)"


def _safe_get_json(url: str, params: Optional[Dict] = None, headers: Optional[Dict] = None, timeout: int = DEFAULT_TIMEOUT) -> Optional[Dict]:
    try:
        h = {"User-Agent": USER_AGENT}
        if headers:
            h.update(headers)
        r = requests.get(url, params=params, headers=h, timeout=timeout)
        if r.status_code == 429:
            time.sleep(1.5)
            r = requests.get(url, params=params, headers=h, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def _safe_get_text(url: str, params: Optional[Dict] = None, timeout: int = DEFAULT_TIMEOUT) -> Optional[str]:
    try:
        r = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        r.raise_for_status()
        return r.text
    except Exception:
        return None


def _hash_id(prefix: str, value: str) -> str:
    digest = hashlib.sha1((value or prefix).encode("utf-8", errors="ignore")).hexdigest()[:14]
    return f"{prefix}_{digest}"


def _first(value, default=""):
    if isinstance(value, list) and value:
        return value[0]
    return value or default


def _abstract_from_openalex_index(index: Optional[Dict]) -> str:
    if not index:
        return ""
    positions: Dict[int, str] = {}
    for word, places in index.items():
        for pos in places:
            positions[int(pos)] = word
    if not positions:
        return ""
    return " ".join(positions[i] for i in sorted(positions))


def search_openalex(query: str, per_page: int = 50, year_from: Optional[int] = None, year_to: Optional[int] = None, open_access_only: bool = False, mailto: str = "") -> List[Paper]:
    filters: List[str] = []
    if year_from:
        filters.append(f"from_publication_date:{year_from}-01-01")
    if year_to:
        filters.append(f"to_publication_date:{year_to}-12-31")
    if open_access_only:
        filters.append("is_oa:true")
    params: Dict[str, str | int] = {
        "search": query,
        "per-page": min(max(per_page, 1), 200),
        "sort": "relevance_score:desc",
    }
    if filters:
        params["filter"] = ",".join(filters)
    if mailto:
        params["mailto"] = mailto
    data = _safe_get_json("https://api.openalex.org/works", params=params)
    if not data:
        return []
    papers: List[Paper] = []
    for item in data.get("results", []):
        title = clean_text(item.get("display_name") or item.get("title") or "")
        if not title:
            continue
        authors = []
        for authorship in item.get("authorships", [])[:8]:
            au = authorship.get("author") or {}
            name = au.get("display_name")
            if name:
                authors.append(name)
        primary = item.get("primary_location") or {}
        source = primary.get("source") or {}
        venue = source.get("display_name") or ""
        open_access = item.get("open_access") or {}
        pdf_url = open_access.get("oa_url") or ""
        if not pdf_url:
            landing = primary.get("landing_page_url") or ""
        else:
            landing = pdf_url
        concepts = [c.get("display_name", "") for c in item.get("concepts", [])[:8] if c.get("display_name")]
        topics = []
        for topic in item.get("topics", [])[:6]:
            if topic.get("display_name"):
                topics.append(topic.get("display_name"))
        abstract = clean_text(_abstract_from_openalex_index(item.get("abstract_inverted_index")))
        doi = item.get("doi") or ""
        if doi.lower().startswith("https://doi.org/"):
            doi = doi[len("https://doi.org/") :]
        pid = doi or item.get("id") or _hash_id("openalex", title)
        papers.append(
            Paper(
                id=f"openalex::{pid}",
                title=title,
                abstract=abstract,
                year=item.get("publication_year"),
                authors=authors,
                venue=venue,
                doi=doi,
                url=item.get("id") or landing,
                pdf_url=pdf_url,
                citation_count=int(item.get("cited_by_count") or 0),
                source="OpenAlex",
                fields=concepts,
                topics=topics or concepts,
            )
        )
    return papers


def search_semantic_scholar(query: str, per_page: int = 50, year_from: Optional[int] = None, year_to: Optional[int] = None, open_access_only: bool = False, api_key: str = "") -> List[Paper]:
    fields = "paperId,title,abstract,year,authors,venue,citationCount,url,externalIds,openAccessPdf,isOpenAccess,fieldsOfStudy,publicationTypes"
    params: Dict[str, str | int] = {"query": query, "limit": min(max(per_page, 1), 100), "fields": fields}
    if year_from and year_to:
        params["year"] = f"{year_from}-{year_to}"
    elif year_from:
        params["year"] = f"{year_from}-"
    elif year_to:
        params["year"] = f"-{year_to}"
    headers = {}
    if api_key:
        headers["x-api-key"] = api_key
    data = _safe_get_json("https://api.semanticscholar.org/graph/v1/paper/search", params=params, headers=headers)
    if not data:
        return []
    papers: List[Paper] = []
    for item in data.get("data", []):
        title = clean_text(item.get("title") or "")
        if not title:
            continue
        oa = item.get("openAccessPdf") or {}
        pdf_url = oa.get("url") or ""
        is_oa = bool(item.get("isOpenAccess") or pdf_url)
        if open_access_only and not is_oa:
            continue
        external = item.get("externalIds") or {}
        doi = external.get("DOI") or ""
        authors = [a.get("name", "") for a in item.get("authors", [])[:8] if a.get("name")]
        fields_of_study = item.get("fieldsOfStudy") or []
        pid = doi or item.get("paperId") or _hash_id("s2", title)
        papers.append(
            Paper(
                id=f"s2::{pid}",
                title=title,
                abstract=clean_text(item.get("abstract") or ""),
                year=item.get("year"),
                authors=authors,
                venue=item.get("venue") or "",
                doi=doi,
                url=item.get("url") or (f"https://doi.org/{doi}" if doi else ""),
                pdf_url=pdf_url,
                citation_count=int(item.get("citationCount") or 0),
                source="Semantic Scholar",
                fields=fields_of_study,
                topics=fields_of_study,
            )
        )
    return papers


def search_crossref(query: str, per_page: int = 50, year_from: Optional[int] = None, year_to: Optional[int] = None, open_access_only: bool = False, mailto: str = "") -> List[Paper]:
    filters: List[str] = []
    if year_from:
        filters.append(f"from-pub-date:{year_from}")
    if year_to:
        filters.append(f"until-pub-date:{year_to}")
    params: Dict[str, str | int] = {
        "query.bibliographic": query,
        "rows": min(max(per_page, 1), 100),
        "sort": "relevance",
        "order": "desc",
    }
    if filters:
        params["filter"] = ",".join(filters)
    if mailto:
        params["mailto"] = mailto
    data = _safe_get_json("https://api.crossref.org/works", params=params)
    if not data:
        return []
    items = (data.get("message") or {}).get("items", [])
    papers: List[Paper] = []
    for item in items:
        title = clean_text(_first(item.get("title"), ""))
        if not title:
            continue
        authors = []
        for au in item.get("author", [])[:8]:
            name = " ".join([au.get("given", ""), au.get("family", "")]).strip()
            if name:
                authors.append(name)
        year = None
        for key in ["published-print", "published-online", "published", "created", "issued"]:
            date_parts = ((item.get(key) or {}).get("date-parts") or [])
            if date_parts and date_parts[0]:
                try:
                    year = int(date_parts[0][0])
                    break
                except Exception:
                    pass
        links = item.get("link") or []
        pdf_url = ""
        for link in links:
            if "pdf" in (link.get("content-type") or "").lower() or (link.get("URL") or "").lower().endswith(".pdf"):
                pdf_url = link.get("URL") or ""
                break
        if open_access_only and not pdf_url:
            continue
        doi = item.get("DOI") or ""
        container_title = clean_text(_first(item.get("container-title"), ""))
        papers.append(
            Paper(
                id=f"crossref::{doi or _hash_id('crossref', title)}",
                title=title,
                abstract=clean_text(item.get("abstract") or ""),
                year=year,
                authors=authors,
                venue=container_title,
                doi=doi,
                url=item.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
                pdf_url=pdf_url,
                citation_count=int(item.get("is-referenced-by-count") or 0),
                source="Crossref",
                fields=[],
                topics=[],
            )
        )
    return papers


def search_arxiv(query: str, per_page: int = 50, year_from: Optional[int] = None, year_to: Optional[int] = None, open_access_only: bool = False) -> List[Paper]:
    # arXiv search is open access by definition, but articles are preprints and may not be peer reviewed.
    search_query = "all:" + query.replace('"', "")
    params = {
        "search_query": search_query,
        "start": 0,
        "max_results": min(max(per_page, 1), 100),
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    xml_text = _safe_get_text("https://export.arxiv.org/api/query", params=params, timeout=DEFAULT_TIMEOUT)
    if not xml_text:
        return []
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    try:
        root = ET.fromstring(xml_text)
    except Exception:
        return []
    papers: List[Paper] = []
    for entry in root.findall("atom:entry", ns):
        title = clean_text(entry.findtext("atom:title", default="", namespaces=ns))
        if not title:
            continue
        abstract = clean_text(entry.findtext("atom:summary", default="", namespaces=ns))
        authors = [clean_text(a.findtext("atom:name", default="", namespaces=ns)) for a in entry.findall("atom:author", ns)]
        authors = [a for a in authors if a][:8]
        published = entry.findtext("atom:published", default="", namespaces=ns)
        year = None
        if published:
            try:
                year = int(published[:4])
            except Exception:
                year = None
        if year_from and year and year < year_from:
            continue
        if year_to and year and year > year_to:
            continue
        arxiv_id = entry.findtext("atom:id", default="", namespaces=ns)
        pdf_url = ""
        for link in entry.findall("atom:link", ns):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href", "")
                break
        cats = [c.attrib.get("term", "") for c in entry.findall("atom:category", ns) if c.attrib.get("term")]
        papers.append(
            Paper(
                id=f"arxiv::{arxiv_id or _hash_id('arxiv', title)}",
                title=title,
                abstract=abstract,
                year=year,
                authors=authors,
                venue="arXiv",
                doi="",
                url=arxiv_id,
                pdf_url=pdf_url,
                citation_count=0,
                source="arXiv",
                fields=cats,
                topics=cats,
            )
        )
    return papers


SOURCE_FUNCTIONS = {
    "OpenAlex": search_openalex,
    "Semantic Scholar": search_semantic_scholar,
    "Crossref": search_crossref,
    "arXiv": search_arxiv,
}
