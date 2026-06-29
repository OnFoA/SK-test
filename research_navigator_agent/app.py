from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from research_agent.models import Paper
from research_agent.processing import (
    build_knowledge_graph,
    papers_to_dataframe,
    search_papers_multi_source,
)
from research_agent.summarizer import answer_question_about_paper, summarize_paper
from research_agent.visualization import (
    keyword_heatmap_figure,
    method_evolution_figure,
    publication_timeline_figure,
    pyvis_graph_html,
    sankey_figure,
)


st.set_page_config(
    page_title="Research Navigator Agent",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
.main-title {font-size: 2.2rem; font-weight: 800; letter-spacing: -0.03em; margin-bottom: 0.2rem;}
.subtle {color: #7b8495; font-size: 0.94rem;}
.metric-card {border: 1px solid rgba(125, 135, 155, 0.25); border-radius: 14px; padding: 1rem; background: rgba(125, 135, 155, 0.06);}
.paper-card {border: 1px solid rgba(125, 135, 155, 0.28); border-radius: 14px; padding: 1rem; margin-bottom: 0.75rem; background: rgba(125, 135, 155, 0.04);}
.badge {display: inline-block; padding: 0.14rem 0.46rem; border-radius: 999px; background: rgba(40, 165, 255, 0.14); border: 1px solid rgba(40, 165, 255, 0.3); font-size: 0.78rem; margin-right: 0.25rem;}
.small-note {font-size: 0.82rem; color: #8c94a3;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(ttl=60 * 60, show_spinner=False)
def cached_search(
    query: str,
    year_from: Optional[int],
    year_to: Optional[int],
    open_access_only: bool,
    mailto: str,
    s2_api_key: str,
    per_query_per_source: int,
) -> Tuple[List[Dict], Dict[str, int]]:
    papers, stats = search_papers_multi_source(
        query,
        target_min_results=30,
        year_from=year_from,
        year_to=year_to,
        open_access_only=open_access_only,
        mailto=mailto,
        s2_api_key=s2_api_key,
        per_query_per_source=per_query_per_source,
    )
    return [p.to_dict() for p in papers], stats


@st.cache_data(ttl=60 * 60 * 24, show_spinner=False)
def cached_summary(paper_dict: Dict, api_key: str, model: str, use_pdf: bool) -> Tuple[str, str]:
    paper = Paper.from_dict(paper_dict)
    return summarize_paper(paper, api_key=api_key, model=model, use_pdf=use_pdf)


def safe_secret(key: str, default: str = "") -> str:
    try:
        return st.secrets.get(key, default) or os.environ.get(key, default) or default
    except Exception:
        return os.environ.get(key, default) or default


def load_papers_from_state() -> List[Paper]:
    return [Paper.from_dict(d) for d in st.session_state.get("papers", [])]


def set_selected_paper(paper_id: str) -> None:
    st.session_state["selected_paper_id"] = paper_id


def selected_paper(papers: List[Paper]) -> Optional[Paper]:
    pid = st.session_state.get("selected_paper_id", "")
    for p in papers:
        if p.id == pid:
            return p
    return None


def sort_papers(papers: List[Paper], sort_by: str) -> List[Paper]:
    if sort_by == "관련도 우선":
        return sorted(papers, key=lambda p: (p.relevance_score, p.citation_count, p.year or 0), reverse=True)
    if sort_by == "최신순":
        return sorted(papers, key=lambda p: (p.year or 0, p.relevance_score), reverse=True)
    if sort_by == "인용 수 우선":
        return sorted(papers, key=lambda p: (p.citation_count, p.relevance_score), reverse=True)
    if sort_by == "Open Access 우선":
        return sorted(papers, key=lambda p: (bool(p.pdf_url), p.relevance_score, p.citation_count), reverse=True)
    return papers


def filter_papers(papers: List[Paper], text_filter: str, paper_type_filter: List[str], method_filter: List[str]) -> List[Paper]:
    result = papers
    if text_filter.strip():
        needle = text_filter.lower().strip()
        result = [p for p in result if needle in (p.title + " " + p.abstract + " " + " ".join(p.keywords)).lower()]
    if paper_type_filter:
        result = [p for p in result if p.paper_type in paper_type_filter]
    if method_filter:
        result = [p for p in result if p.method_family in method_filter]
    return result


def render_paper_card(paper: Paper, index: int) -> None:
    with st.container(border=True):
        cols = st.columns([0.78, 0.22])
        with cols[0]:
            st.markdown(f"#### {index}. {paper.title}")
            authors = ", ".join(paper.authors[:4]) if paper.authors else "저자 정보 없음"
            st.markdown(
                f"<span class='badge'>{paper.year or '연도 N/A'}</span>"
                f"<span class='badge'>{paper.paper_type}</span>"
                f"<span class='badge'>{paper.method_family}</span>"
                f"<span class='badge'>{'Open Access' if paper.pdf_url else 'PDF 불확실'}</span>",
                unsafe_allow_html=True,
            )
            st.caption(f"{authors} · {paper.venue or 'Venue N/A'} · 출처: {paper.source}")
            if paper.abstract:
                st.write(paper.abstract[:420] + ("..." if len(paper.abstract) > 420 else ""))
            else:
                st.write("초록 정보가 없습니다. 제목·메타데이터 기준으로만 표시됩니다.")
            if paper.keywords:
                st.caption("키워드: " + ", ".join(paper.keywords[:6]))
        with cols[1]:
            st.metric("관련도", f"{paper.relevance_score:.1f}")
            st.metric("인용 수", f"{paper.citation_count:,}")
            if st.button("1-page summary 보기", key=f"summary_btn_{paper.id}", use_container_width=True):
                set_selected_paper(paper.id)
                st.session_state["active_tab_hint"] = "summary"
                st.rerun()
            if paper.url:
                st.link_button("원문/메타데이터", paper.url, use_container_width=True)
            elif paper.pdf_url:
                st.link_button("PDF", paper.pdf_url, use_container_width=True)


def render_empty_landing() -> None:
    st.markdown("<div class='main-title'>Research Navigator Agent</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='subtle'>키워드를 입력하면 관련 논문을 최소 30개 이상 찾는 것을 목표로 검색하고, "
        "연구 트렌드와 논문 관계망을 시각화한 뒤, 선택 논문을 1-page summary로 정리합니다.</div>",
        unsafe_allow_html=True,
    )
    st.divider()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("1. 왼쪽 사이드바에 관심 키워드를 입력하세요. 예: `LLM agent, RAG, tool use`")
    with c2:
        st.info("2. 검색 버튼을 누르면 OpenAlex, Semantic Scholar, arXiv, Crossref에서 논문을 수집합니다.")
    with c3:
        st.info("3. 트렌드·관계망을 확인하고 논문 카드를 눌러 요약을 생성합니다.")
    st.markdown("### 과제용 핵심 화면")
    st.markdown(
        "- 논문 검색 결과: 관련도, 최신성, 인용 수, Open Access 여부 표시\n"
        "- 연구 트렌드: 연도별 논문 수, 방법론 변화, 키워드 heatmap, Sankey Diagram\n"
        "- Research Knowledge Map: 논문·키워드·방법론 관계망\n"
        "- 선택 논문 1-page summary: 연구 문제, 기여점, 방법론, 결과, 한계점"
    )


# Sidebar
with st.sidebar:
    st.title("🧭 Research Navigator")
    st.caption("논문 탐색 · 트렌드 분석 · 관계망 · 클릭형 요약")

    query = st.text_area(
        "관심 키워드",
        value="LLM agent, retrieval augmented generation, tool use",
        height=92,
        help="쉼표로 여러 키워드를 입력하세요. 한국어 일부 용어는 내부 사전으로 영어 검색어를 보강합니다.",
    )

    st.markdown("**검색 목표**: 최소 30개 이상 수집. 결과가 부족한 신생 분야는 가능한 범위까지 수집합니다.")

    period = st.selectbox("검색 기간", ["전체", "최근 3년", "최근 5년", "최근 10년", "직접 입력"], index=0)
    current_year = pd.Timestamp.utcnow().year
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    if period == "최근 3년":
        year_from, year_to = current_year - 2, current_year
    elif period == "최근 5년":
        year_from, year_to = current_year - 4, current_year
    elif period == "최근 10년":
        year_from, year_to = current_year - 9, current_year
    elif period == "직접 입력":
        cols = st.columns(2)
        year_from = cols[0].number_input("시작 연도", value=current_year - 5, min_value=1900, max_value=current_year, step=1)
        year_to = cols[1].number_input("종료 연도", value=current_year, min_value=1900, max_value=current_year, step=1)

    sort_by = st.selectbox("정렬 기준", ["관련도 우선", "최신순", "인용 수 우선", "Open Access 우선"], index=0)
    open_access_only = st.checkbox("Open Access 가능 논문만 검색", value=False)

    with st.expander("고급 설정"):
        per_query_per_source = st.slider("검색 확장 강도", 20, 100, 50, 10, help="공개 API별·쿼리별 요청 개수입니다. 값이 클수록 오래 걸릴 수 있습니다.")
        mailto = st.text_input("Crossref/OpenAlex polite email 선택", value=safe_secret("CONTACT_EMAIL", ""), help="선택 사항입니다.")
        s2_api_key = st.text_input("Semantic Scholar API Key 선택", value=safe_secret("S2_API_KEY", ""), type="password")

    with st.expander("LLM 요약 설정"):
        secret_openai_key = safe_secret("OPENAI_API_KEY", "")
        openai_key_input = st.text_input("LLM API Key", value=secret_openai_key, type="password", help="설정하지 않아도 검색·그래프·간이 요약은 동작합니다.")
        model_name = st.text_input("모델명", value=safe_secret("OPENAI_MODEL", "gpt-4o-mini"))

    search_clicked = st.button("논문 검색 시작", type="primary", use_container_width=True)


if search_clicked:
    if not query.strip():
        st.error("관심 키워드를 입력하세요.")
    else:
        with st.spinner("관련 논문을 검색하고 중복 제거·랭킹·트렌드 데이터를 준비하는 중입니다..."):
            paper_dicts, stats = cached_search(
                query=query,
                year_from=int(year_from) if year_from else None,
                year_to=int(year_to) if year_to else None,
                open_access_only=open_access_only,
                mailto=mailto.strip(),
                s2_api_key=s2_api_key.strip(),
                per_query_per_source=per_query_per_source,
            )
            st.session_state["papers"] = paper_dicts
            st.session_state["stats"] = stats
            st.session_state["last_query"] = query
            if paper_dicts and not st.session_state.get("selected_paper_id"):
                st.session_state["selected_paper_id"] = paper_dicts[0]["id"]
        st.rerun()


papers = load_papers_from_state()
stats = st.session_state.get("stats", {})

if not papers:
    render_empty_landing()
    st.stop()

# Apply global sorting/filtering.
all_types = sorted(set(p.paper_type for p in papers))
all_methods = sorted(set(p.method_family for p in papers))

st.markdown("<div class='main-title'>Research Navigator Agent</div>", unsafe_allow_html=True)
st.markdown(
    f"<div class='subtle'>검색어: <b>{st.session_state.get('last_query', query)}</b> · "
    f"고유 논문 {len(papers)}개 · 쿼리 변형 {stats.get('queries_used', 0)}/{stats.get('query_variants', 0)}개 사용</div>",
    unsafe_allow_html=True,
)

if len(papers) < 30:
    st.warning(f"현재 조건에서 {len(papers)}개의 고유 논문을 찾았습니다. 신생 분야이거나 검색 범위가 좁을 수 있습니다. 키워드나 기간을 넓히면 결과가 늘어날 수 있습니다.")
else:
    st.success(f"최소 목표 30개를 충족했습니다. 총 {len(papers)}개의 고유 논문을 찾았습니다.")

metric_cols = st.columns(5)
metric_cols[0].metric("고유 논문", f"{len(papers):,}")
metric_cols[1].metric("Open Access", f"{sum(1 for p in papers if p.pdf_url):,}")
metric_cols[2].metric("Survey/Review", f"{sum(1 for p in papers if p.paper_type == 'Survey / Review'):,}")
metric_cols[3].metric("최근 논문", f"{sum(1 for p in papers if p.paper_type == 'Recent Paper'):,}")
metric_cols[4].metric("최대 인용 수", f"{max([p.citation_count for p in papers] or [0]):,}")

st.caption(
    "출처별 수집량: "
    + " · ".join([f"{k}: {v}" for k, v in stats.items() if k not in ["unique_results", "queries_used", "query_variants"]])
)

# Controls above tabs.
control_cols = st.columns([0.36, 0.32, 0.32])
text_filter = control_cols[0].text_input("목록 내 검색", value="", placeholder="title / abstract / keyword")
paper_type_filter = control_cols[1].multiselect("논문 유형 필터", all_types, default=[])
method_filter = control_cols[2].multiselect("방법론 필터", all_methods, default=[])

filtered = filter_papers(papers, text_filter, paper_type_filter, method_filter)
filtered = sort_papers(filtered, sort_by)

results_tab, trend_tab, graph_tab, summary_tab, qa_tab = st.tabs(
    ["1. 논문 검색 결과", "2. 연구 트렌드", "3. 논문/지식 관계망", "4. 선택 논문 요약", "5. 논문 Q&A"]
)

with results_tab:
    st.subheader("논문 검색 결과")
    st.caption("관련도 점수는 키워드 매칭, 초록 정보량, 인용 수, 최신성, Open Access 여부를 조합한 내부 점수입니다.")

    df = papers_to_dataframe(filtered)
    with st.expander("표 형태로 보기 / CSV 다운로드", expanded=False):
        if not df.empty:
            display_cols = ["title", "year", "authors", "venue", "citation_count", "paper_type", "method_family", "relevance_score", "open_access", "source", "url"]
            st.dataframe(df[display_cols], use_container_width=True, hide_index=True)
            st.download_button("CSV 다운로드", data=df.to_csv(index=False).encode("utf-8-sig"), file_name="research_navigator_papers.csv", mime="text/csv")
        else:
            st.info("현재 필터 조건에 맞는 논문이 없습니다.")

    page_size = st.selectbox("페이지당 논문 수", [10, 20, 30, 50], index=1)
    max_page = max(1, (len(filtered) + page_size - 1) // page_size)
    page = st.number_input("페이지", min_value=1, max_value=max_page, value=1, step=1)
    start = (page - 1) * page_size
    end = start + page_size
    st.write(f"표시 중: {start + 1 if filtered else 0}–{min(end, len(filtered))} / {len(filtered)}")
    for idx, paper in enumerate(filtered[start:end], start=start + 1):
        render_paper_card(paper, idx)

with trend_tab:
    st.subheader("연구 트렌드 시각화")
    st.caption("검색된 논문들의 제목, 초록, 연도, 메타데이터를 기반으로 한 탐색적 분석입니다. 방법론 흐름은 자동 분류 기반 추정입니다.")

    fig1 = publication_timeline_figure(filtered)
    if fig1.data:
        st.plotly_chart(fig1, use_container_width=True)
    else:
        st.info("연도 정보가 충분하지 않아 연도별 그래프를 생성할 수 없습니다.")

    fig2 = method_evolution_figure(filtered)
    if fig2.data:
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("방법론 변화 그래프를 생성할 데이터가 부족합니다.")

    fig3 = keyword_heatmap_figure(filtered)
    if fig3.data:
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("키워드 heatmap을 생성할 데이터가 부족합니다.")

    fig4 = sankey_figure(filtered)
    if fig4.data:
        st.plotly_chart(fig4, use_container_width=True)
        st.caption("Sankey Diagram은 검색된 논문의 기간별 방법론 분포를 바탕으로 연구 흐름을 근사한 시각화입니다.")

with graph_tab:
    st.subheader("Research Knowledge Map")
    st.caption("점은 논문·키워드·방법론을, 선은 검색 관련성·방법론 분류·키워드 공유·초록/제목 유사도를 의미합니다.")
    graph_cols = st.columns([0.25, 0.25, 0.5])
    max_papers_for_graph = graph_cols[0].slider("그래프 표시 논문 수", 20, min(120, max(20, len(filtered))), min(70, max(20, len(filtered))), 10)
    similarity_threshold = graph_cols[1].slider("유사도 선 기준", 0.05, 0.30, 0.12, 0.01)
    graph_cols[2].markdown(
        "**색상 범례** · 흰색: 검색어 · 파란색: 논문 · 보라색: 키워드 · 초록색: 방법론  \\n"
        "**선 유형** · 실선: 검색/키워드/방법론 관계 · 점선: 제목/초록 유사도"
    )
    if len(filtered) == 0:
        st.info("그래프를 만들 논문이 없습니다.")
    else:
        with st.spinner("관계망 생성 중..."):
            G = build_knowledge_graph(filtered, st.session_state.get("last_query", query), max_papers=max_papers_for_graph, similarity_threshold=similarity_threshold)
            html = pyvis_graph_html(G)
        components.html(html, height=720, scrolling=False)

        graph_select_options = {f"{p.title[:80]} ({p.year or 'N/A'})": p.id for p in filtered[:max_papers_for_graph]}
        selected_label = st.selectbox("관계망에서 확인한 논문 선택", list(graph_select_options.keys()))
        if st.button("선택 논문을 요약 탭으로 보내기", use_container_width=True):
            set_selected_paper(graph_select_options[selected_label])
            st.rerun()

with summary_tab:
    st.subheader("선택 논문 1-Page Summary")
    paper = selected_paper(papers)
    if not paper:
        st.info("논문 목록 또는 관계망에서 요약할 논문을 선택하세요.")
    else:
        st.markdown(f"### {paper.title}")
        st.caption(f"{paper.year or '연도 N/A'} · {paper.venue or 'Venue N/A'} · {', '.join(paper.authors[:5]) if paper.authors else '저자 정보 없음'}")
        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("관련도", f"{paper.relevance_score:.1f}")
        col_b.metric("인용 수", f"{paper.citation_count:,}")
        col_c.metric("방법론", paper.method_family[:24])
        col_d.metric("Open Access", "가능" if paper.pdf_url else "불확실")

        use_pdf = st.checkbox("Open Access PDF가 있으면 본문 기반 분석 시도", value=True)
        if st.button("요약 생성 / 갱신", type="primary", use_container_width=True):
            with st.spinner("선택 논문을 분석하는 중입니다..."):
                summary_md, source_status = cached_summary(paper.to_dict(), openai_key_input.strip(), model_name.strip() or "gpt-4o-mini", use_pdf)
                st.session_state["last_summary"] = summary_md
                st.session_state["last_summary_paper_id"] = paper.id
                st.session_state["last_summary_status"] = source_status

        if st.session_state.get("last_summary_paper_id") == paper.id and st.session_state.get("last_summary"):
            st.caption("분석 기준: " + st.session_state.get("last_summary_status", ""))
            st.markdown(st.session_state["last_summary"])
            st.download_button(
                "요약 Markdown 다운로드",
                data=st.session_state["last_summary"].encode("utf-8"),
                file_name="paper_1page_summary.md",
                mime="text/markdown",
            )
        else:
            st.info("위 버튼을 눌러 선택 논문의 1-page summary를 생성하세요. LLM API 키가 없으면 초록/메타데이터 기반 간이 요약이 생성됩니다.")

with qa_tab:
    st.subheader("선택 논문 기반 Q&A")
    paper = selected_paper(papers)
    if not paper:
        st.info("먼저 논문을 선택하세요.")
    else:
        st.markdown(f"선택 논문: **{paper.title}**")
        question = st.text_area("질문", value="이 논문의 핵심 기여점과 한계점은 무엇인가요?", height=90)
        if st.button("답변 생성", type="primary"):
            with st.spinner("논문 근거 기반 답변 생성 중..."):
                answer = answer_question_about_paper(paper, question, api_key=openai_key_input.strip(), model=model_name.strip() or "gpt-4o-mini")
                st.markdown(answer)
