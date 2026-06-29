from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from .models import Paper
from .sources import search_arxiv, search_crossref, search_openalex, search_semantic_scholar
from .text_utils import (
    assign_method_family,
    classify_paper_type,
    contains_korean,
    extract_paper_keywords,
    jaccard_similarity,
    lexical_relevance_score,
    normalize_title,
    split_user_terms,
    top_keywords,
    translate_known_korean_terms,
)


def plan_search_queries(user_query: str) -> List[str]:
    """Create multiple scholarly search queries from the user's keywords.

    This is intentionally deterministic so the app works without an LLM key.
    If the user enters Korean terms, a small dictionary-based expansion is used.
    """
    terms = split_user_terms(user_query)
    queries: List[str] = []
    raw = " ".join(terms).strip()
    if raw:
        queries.append(raw)
    if len(terms) > 1:
        queries.append(" ".join(terms))
        queries.extend(terms)
    translated = translate_known_korean_terms(user_query)
    if translated:
        queries.insert(0, translated)
    # Add scholarly-review and trend oriented variants. They help catch survey papers.
    base_for_expansion = translated or raw
    if base_for_expansion:
        for suffix in ["survey", "review", "benchmark", "method", "framework", "trend"]:
            queries.append(f"{base_for_expansion} {suffix}")
    # Keep stable order and remove duplicates.
    unique = []
    seen = set()
    for q in queries:
        q = " ".join(q.split())
        if len(q) < 2:
            continue
        key = q.lower()
        if key not in seen:
            seen.add(key)
            unique.append(q)
    return unique[:12]


def deduplicate_papers(papers: Sequence[Paper]) -> List[Paper]:
    buckets: Dict[str, Paper] = {}
    for paper in papers:
        title_key = normalize_title(paper.title)
        if not title_key:
            continue
        doi_key = (paper.doi or "").lower().replace("https://doi.org/", "").strip()
        key = f"doi::{doi_key}" if doi_key else f"title::{title_key}"
        if key not in buckets:
            buckets[key] = paper
            continue
        existing = buckets[key]
        # Merge metadata. Prefer richer abstracts, URLs, PDFs, higher citation count, and combined sources.
        if len(paper.abstract or "") > len(existing.abstract or ""):
            existing.abstract = paper.abstract
        if not existing.pdf_url and paper.pdf_url:
            existing.pdf_url = paper.pdf_url
        if not existing.url and paper.url:
            existing.url = paper.url
        if not existing.doi and paper.doi:
            existing.doi = paper.doi
        if not existing.venue and paper.venue:
            existing.venue = paper.venue
        if not existing.year and paper.year:
            existing.year = paper.year
        existing.citation_count = max(existing.citation_count or 0, paper.citation_count or 0)
        existing.authors = list(dict.fromkeys((existing.authors or []) + (paper.authors or [])))[:10]
        existing.fields = list(dict.fromkeys((existing.fields or []) + (paper.fields or [])))[:10]
        existing.topics = list(dict.fromkeys((existing.topics or []) + (paper.topics or [])))[:10]
        existing.source = " + ".join(dict.fromkeys(existing.source.split(" + ") + paper.source.split(" + ")))
    return list(buckets.values())


def enrich_and_rank_papers(papers: Sequence[Paper], query: str) -> List[Paper]:
    current_year = datetime.utcnow().year
    citation_values = [max(0, p.citation_count or 0) for p in papers]
    max_log_citations = max([math.log1p(v) for v in citation_values] or [1.0]) or 1.0
    for p in papers:
        p.method_family = assign_method_family(p.title, p.abstract)
        p.keywords = extract_paper_keywords(p.title, p.abstract, top_n=6)
        p.paper_type = classify_paper_type(p.title, p.year, p.citation_count or 0, current_year)
        lexical = lexical_relevance_score(query, p.title, p.abstract, p.topics + p.fields)
        citation_component = math.log1p(max(0, p.citation_count or 0)) / max_log_citations
        if p.year:
            recency_component = max(0.0, min(1.0, (p.year - 1990) / max(1, current_year - 1990)))
        else:
            recency_component = 0.4
        abstract_component = 0.6 if len(p.abstract or "") > 300 else 0.2 if p.abstract else 0
        oa_component = 0.25 if p.pdf_url else 0
        p.relevance_score = round(min(100.0, lexical * 7.0 + citation_component * 15 + recency_component * 10 + abstract_component * 8 + oa_component * 8), 1)
    return sorted(papers, key=lambda x: (x.relevance_score, x.citation_count or 0, x.year or 0), reverse=True)


def search_papers_multi_source(
    user_query: str,
    target_min_results: int = 30,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    open_access_only: bool = False,
    mailto: str = "",
    s2_api_key: str = "",
    per_query_per_source: int = 50,
) -> Tuple[List[Paper], Dict[str, int]]:
    """Search several metadata providers until at least target_min_results are found or queries are exhausted."""
    queries = plan_search_queries(user_query)
    all_papers: List[Paper] = []
    source_counts: Dict[str, int] = defaultdict(int)
    tried_queries = 0

    for q in queries:
        tried_queries += 1
        source_batches = [
            ("OpenAlex", search_openalex(q, per_page=per_query_per_source, year_from=year_from, year_to=year_to, open_access_only=open_access_only, mailto=mailto)),
            ("Semantic Scholar", search_semantic_scholar(q, per_page=per_query_per_source, year_from=year_from, year_to=year_to, open_access_only=open_access_only, api_key=s2_api_key)),
            ("arXiv", search_arxiv(q, per_page=min(per_query_per_source, 50), year_from=year_from, year_to=year_to, open_access_only=open_access_only)),
            ("Crossref", search_crossref(q, per_page=per_query_per_source, year_from=year_from, year_to=year_to, open_access_only=open_access_only, mailto=mailto)),
        ]
        for source, batch in source_batches:
            source_counts[source] += len(batch)
            all_papers.extend(batch)
        unique_now = deduplicate_papers(all_papers)
        # Run at least 2 query variants when possible; this improves breadth and helps trend/graph views.
        if len(unique_now) >= target_min_results and tried_queries >= 2:
            all_papers = unique_now
            # Continue one extra query for breadth if the first two queries were too narrow.
            if tried_queries >= 3:
                break
        # Avoid hammering public APIs.
        time.sleep(0.25)

    deduped = deduplicate_papers(all_papers)
    ranked = enrich_and_rank_papers(deduped, user_query)
    stats = dict(source_counts)
    stats["unique_results"] = len(ranked)
    stats["queries_used"] = tried_queries
    stats["query_variants"] = len(queries)
    return ranked, stats


def papers_to_dataframe(papers: Sequence[Paper]) -> pd.DataFrame:
    rows = []
    for p in papers:
        rows.append(
            {
                "id": p.id,
                "title": p.title,
                "year": p.year,
                "authors": ", ".join(p.authors[:4]),
                "venue": p.venue,
                "citation_count": p.citation_count,
                "source": p.source,
                "paper_type": p.paper_type,
                "method_family": p.method_family,
                "relevance_score": p.relevance_score,
                "open_access": bool(p.pdf_url),
                "doi": p.doi,
                "url": p.url,
                "pdf_url": p.pdf_url,
                "keywords": ", ".join(p.keywords),
                "abstract": p.abstract,
            }
        )
    return pd.DataFrame(rows)


def publication_count_df(papers: Sequence[Paper]) -> pd.DataFrame:
    years = [p.year for p in papers if p.year]
    if not years:
        return pd.DataFrame(columns=["year", "count"])
    counter = Counter(years)
    return pd.DataFrame([{"year": year, "count": count} for year, count in sorted(counter.items())])


def method_evolution_df(papers: Sequence[Paper]) -> pd.DataFrame:
    rows = []
    for p in papers:
        if p.year:
            rows.append({"year": p.year, "method_family": p.method_family or "Other", "count": 1})
    if not rows:
        return pd.DataFrame(columns=["year", "method_family", "count"])
    df = pd.DataFrame(rows)
    return df.groupby(["year", "method_family"], as_index=False)["count"].sum()


def keyword_heatmap_df(papers: Sequence[Paper], top_n: int = 12) -> pd.DataFrame:
    docs = [f"{p.title} {p.abstract}" for p in papers]
    terms = top_keywords(docs, top_n=top_n)
    rows = []
    for p in papers:
        if not p.year:
            continue
        text = f"{p.title} {p.abstract}".lower()
        for term in terms:
            if term in text:
                rows.append({"year": p.year, "keyword": term, "count": 1})
    if not rows:
        return pd.DataFrame(columns=["year", "keyword", "count"])
    df = pd.DataFrame(rows)
    return df.groupby(["year", "keyword"], as_index=False)["count"].sum()


def period_label(year: int, min_year: int, max_year: int) -> str:
    if max_year <= min_year:
        return "Recent"
    one = min_year + (max_year - min_year) / 3
    two = min_year + 2 * (max_year - min_year) / 3
    if year <= one:
        return "Early"
    if year <= two:
        return "Middle"
    return "Recent"


def sankey_data(papers: Sequence[Paper], top_methods_per_period: int = 4) -> Tuple[List[str], List[int], List[int], List[int]]:
    years = [p.year for p in papers if p.year]
    if not years:
        return [], [], [], []
    min_year, max_year = min(years), max(years)
    period_method_counts: Dict[str, Counter] = {"Early": Counter(), "Middle": Counter(), "Recent": Counter()}
    for p in papers:
        if not p.year:
            continue
        period_method_counts[period_label(p.year, min_year, max_year)][p.method_family or "Other"] += 1

    labels: List[str] = []
    for period in ["Early", "Middle", "Recent"]:
        for method, _ in period_method_counts[period].most_common(top_methods_per_period):
            labels.append(f"{period}: {method}")
    labels = list(dict.fromkeys(labels))
    index = {label: i for i, label in enumerate(labels)}
    sources: List[int] = []
    targets: List[int] = []
    values: List[int] = []
    for p1, p2 in [("Early", "Middle"), ("Middle", "Recent")]:
        top1 = period_method_counts[p1].most_common(top_methods_per_period)
        top2 = period_method_counts[p2].most_common(top_methods_per_period)
        if not top1 or not top2:
            continue
        total2 = sum(c for _, c in top2) or 1
        for m1, c1 in top1:
            for m2, c2 in top2:
                source_label = f"{p1}: {m1}"
                target_label = f"{p2}: {m2}"
                if source_label not in index or target_label not in index:
                    continue
                # Approximate flow weight by proportional overlap in period-level prominence.
                weight = max(1, int(round((c1 * c2) / total2)))
                sources.append(index[source_label])
                targets.append(index[target_label])
                values.append(weight)
    return labels, sources, targets, values


def build_knowledge_graph(papers: Sequence[Paper], query: str, max_papers: int = 70, similarity_threshold: float = 0.12) -> nx.Graph:
    """Build a compact research graph with paper, keyword, and method nodes."""
    G = nx.Graph()
    selected = sorted(papers, key=lambda p: (p.relevance_score, p.citation_count or 0), reverse=True)[:max_papers]
    G.add_node(
        "query::root",
        label="Search Query",
        type="query",
        title=f"사용자 검색어: {query}",
        size=28,
        color="#ffffff",
    )
    # Compute globally important keywords.
    global_terms = top_keywords([f"{p.title} {p.abstract}" for p in selected], top_n=18)
    term_set = set(global_terms)
    for p in selected:
        paper_node = f"paper::{p.id}"
        size = 10 + min(28, math.sqrt(max(0, p.citation_count or 0) + 1) * 1.8)
        title = (
            f"<b>{p.title}</b><br>연도: {p.year or 'N/A'}<br>인용 수: {p.citation_count}<br>"
            f"유형: {p.paper_type}<br>방법론: {p.method_family}<br>출처: {p.source}"
        )
        G.add_node(
            paper_node,
            label=(p.title[:38] + "…") if len(p.title) > 38 else p.title,
            type="paper",
            paper_id=p.id,
            title=title,
            size=size,
            color="#28a5ff",
            year=p.year or 0,
            citation_count=p.citation_count or 0,
        )
        # Connect paper to query if lexically relevant.
        G.add_edge("query::root", paper_node, relation="search_result", weight=max(1, int(p.relevance_score // 20) + 1), title="검색 결과")

        method = p.method_family or "Other"
        method_node = f"method::{method}"
        if not G.has_node(method_node):
            G.add_node(method_node, label=method, type="method", title=f"방법론: {method}", size=22, color="#00d16f")
        G.add_edge(paper_node, method_node, relation="uses_method", weight=2, title="방법론 분류")

        for kw in p.keywords:
            if kw not in term_set:
                continue
            kw_node = f"keyword::{kw}"
            if not G.has_node(kw_node):
                G.add_node(kw_node, label=kw, type="keyword", title=f"핵심 키워드: {kw}", size=14, color="#ff3bd5")
            G.add_edge(paper_node, kw_node, relation="has_keyword", weight=1, title="키워드 공유")

    # Similarity edges between papers. Limit to avoid hairball graph.
    paper_nodes = [n for n, data in G.nodes(data=True) if data.get("type") == "paper"]
    id_to_paper = {f"paper::{p.id}": p for p in selected}
    similarity_edges: List[Tuple[str, str, float]] = []
    for i, n1 in enumerate(paper_nodes):
        p1 = id_to_paper.get(n1)
        if not p1:
            continue
        text1 = f"{p1.title} {p1.abstract}"
        for n2 in paper_nodes[i + 1 :]:
            p2 = id_to_paper.get(n2)
            if not p2:
                continue
            sim = jaccard_similarity(text1, f"{p2.title} {p2.abstract}")
            if sim >= similarity_threshold:
                similarity_edges.append((n1, n2, sim))
    similarity_edges = sorted(similarity_edges, key=lambda x: x[2], reverse=True)[:120]
    for n1, n2, sim in similarity_edges:
        G.add_edge(n1, n2, relation="semantic_similarity", weight=max(1, int(sim * 10)), title=f"초록/제목 유사도: {sim:.2f}")
    return G
