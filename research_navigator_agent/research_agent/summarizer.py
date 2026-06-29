from __future__ import annotations

import io
import re
from typing import Dict, List, Optional, Tuple

import requests
from pypdf import PdfReader

from .models import Paper
from .text_utils import clean_text

USER_AGENT = "ResearchNavigatorAgent/1.0 (paper-summary-demo)"


def fetch_pdf_text(pdf_url: str, max_pages: int = 12, max_chars: int = 36000) -> Tuple[str, str]:
    """Download an open PDF and extract text. Returns (text, status_message)."""
    if not pdf_url:
        return "", "PDF URL 없음"
    try:
        r = requests.get(pdf_url, headers={"User-Agent": USER_AGENT}, timeout=24)
        r.raise_for_status()
        content = r.content
        if len(content) < 1024:
            return "", "PDF 응답이 너무 작음"
        reader = PdfReader(io.BytesIO(content))
        texts: List[str] = []
        for i, page in enumerate(reader.pages[:max_pages]):
            try:
                page_text = page.extract_text() or ""
                if page_text:
                    texts.append(page_text)
            except Exception:
                continue
        text = clean_text("\n".join(texts))[:max_chars]
        if not text:
            return "", "PDF 텍스트 추출 실패"
        return text, f"Open Access PDF {min(max_pages, len(reader.pages))}페이지 기반 분석"
    except Exception as exc:
        return "", f"PDF 접근 실패: {type(exc).__name__}"


def _paper_metadata_block(paper: Paper) -> str:
    return f"""
제목: {paper.title}
저자: {', '.join(paper.authors[:8]) if paper.authors else 'N/A'}
연도: {paper.year or 'N/A'}
학회/저널: {paper.venue or 'N/A'}
DOI: {paper.doi or 'N/A'}
URL: {paper.url or paper.pdf_url or 'N/A'}
인용 수: {paper.citation_count}
논문 유형: {paper.paper_type}
방법론 분류: {paper.method_family}
핵심 키워드: {', '.join(paper.keywords) if paper.keywords else 'N/A'}
초록: {paper.abstract or 'N/A'}
""".strip()


def generate_fallback_summary(paper: Paper, pdf_status: str = "") -> str:
    abstract = paper.abstract or "초록 정보가 충분하지 않습니다. 공개 API에서 확보한 메타데이터만 기반으로 간이 요약합니다."
    first_sentence = re.split(r"(?<=[.!?])\s+", abstract.strip())[0] if abstract else "논문 초록이 제공되지 않았습니다."
    kws = ", ".join(paper.keywords[:6]) if paper.keywords else "확인 필요"
    access_note = pdf_status or ("Open Access PDF 가능" if paper.pdf_url else "전문 PDF 접근 불확실")
    return f"""
# 논문 1-Page Summary

## 1. 논문 정보
- 제목: {paper.title}
- 저자: {', '.join(paper.authors[:5]) if paper.authors else 'N/A'}
- 연도: {paper.year or 'N/A'}
- 학회/저널: {paper.venue or 'N/A'}
- DOI/URL: {paper.doi or paper.url or 'N/A'}
- 데이터 기준: {access_note}

## 2. 한 줄 결론
{first_sentence}

## 3. 연구 문제
이 논문은 `{paper.method_family}` 계열의 접근을 사용하거나 관련 분야에 속하는 연구로 분류됩니다. 초록 기준으로는 `{kws}`와 관련된 문제를 다룹니다.

## 4. 기존 연구의 한계
공개 메타데이터만으로는 기존 연구의 한계를 확정하기 어렵습니다. Open Access PDF가 있거나 LLM API 키가 설정된 경우 본문 기반으로 더 정밀하게 추출할 수 있습니다.

## 5. 핵심 아이디어
초록 요약: {abstract[:900]}{'...' if len(abstract) > 900 else ''}

## 6. 방법론
- 자동 분류된 방법론: {paper.method_family}
- 핵심 키워드: {kws}

## 7. 실험 및 결과
공개 메타데이터만으로는 데이터셋, baseline, 수치 성능을 안정적으로 확인하기 어렵습니다. 논문 PDF 접근 또는 본문 기반 요약 단계가 필요합니다.

## 8. 한계점
- 이 요약은 현재 확보된 제목·초록·메타데이터 중심의 간이 요약입니다.
- 수치 결과와 한계점은 본문 접근 가능 여부에 따라 보강되어야 합니다.

## 9. 이 논문이 관계망에서 차지하는 위치
- 논문 유형: {paper.paper_type}
- 방법론 cluster: {paper.method_family}
- 인용 수: {paper.citation_count}
- Open Access PDF: {'가능' if paper.pdf_url else '불확실'}

## 10. 후속 질문 추천
1. 이 논문이 해결하려는 핵심 문제는 무엇인가?
2. 같은 cluster에 있는 논문들과 어떤 점이 다른가?
3. 이 방법론이 최근 연구 흐름에서 어떤 위치를 차지하는가?
""".strip()


def generate_llm_summary(paper: Paper, context_text: str, api_key: str, model: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    metadata = _paper_metadata_block(paper)
    context = context_text or paper.abstract or ""
    prompt = f"""
너는 학술 논문을 한국어로 정리하는 연구 보조 에이전트다.
아래 논문 메타데이터와 본문/초록 내용을 근거로 1-page summary를 작성하라.

규칙:
- 논문에 없는 내용을 단정하지 말 것.
- 데이터셋, 성능 수치, baseline은 본문에서 확인될 때만 명시할 것.
- 확인되지 않으면 '본문/초록에서 명확히 확인되지 않음'이라고 써라.
- 저자의 주장과 에이전트의 해석을 구분하라.
- 한국어로 작성하라.

출력 형식:
# 논문 1-Page Summary
## 1. 논문 정보
## 2. 한 줄 결론
## 3. 연구 문제
## 4. 기존 연구의 한계
## 5. 핵심 아이디어와 기여점
## 6. 방법론
## 7. 실험 및 결과
## 8. 한계점
## 9. 핵심 용어 설명
## 10. 이 논문이 관계망에서 차지하는 위치
## 11. 내가 얻을 수 있는 인사이트
## 12. 후속 질문 추천

[메타데이터]
{metadata}

[본문/초록]
{context[:36000]}
""".strip()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a careful academic research assistant. Answer in Korean."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def summarize_paper(paper: Paper, api_key: str = "", model: str = "gpt-4o-mini", use_pdf: bool = True) -> Tuple[str, str]:
    """Return (summary_markdown, source_status)."""
    pdf_text = ""
    pdf_status = ""
    if use_pdf and paper.pdf_url:
        pdf_text, pdf_status = fetch_pdf_text(paper.pdf_url)
    context = pdf_text or paper.abstract or ""
    source_status = pdf_status or ("초록/메타데이터 기반 분석" if paper.abstract else "메타데이터 기반 분석")
    if api_key and context:
        try:
            return generate_llm_summary(paper, context, api_key=api_key, model=model), source_status
        except Exception as exc:
            fallback = generate_fallback_summary(paper, pdf_status=f"LLM 요약 실패 후 fallback 사용: {type(exc).__name__}; {source_status}")
            return fallback, source_status
    return generate_fallback_summary(paper, pdf_status=source_status), source_status


def answer_question_about_paper(paper: Paper, question: str, api_key: str = "", model: str = "gpt-4o-mini") -> str:
    if not question.strip():
        return "질문을 입력하세요."
    context = paper.abstract or ""
    if paper.pdf_url:
        pdf_text, _ = fetch_pdf_text(paper.pdf_url, max_pages=8, max_chars=25000)
        if pdf_text:
            context = pdf_text
    if not api_key:
        return "LLM API 키가 설정되지 않아 Q&A 기능은 비활성화되어 있습니다. 현재 앱은 논문 검색, 트렌드, 관계망, 간이 요약은 사용할 수 있습니다."
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        prompt = f"""
아래 논문 내용만 근거로 사용자의 질문에 한국어로 답하라.
근거가 부족하면 부족하다고 말하라.

논문: {paper.title}
내용:
{context[:30000]}

질문: {question}
""".strip()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You answer questions grounded in the provided paper text. Answer in Korean."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        return f"Q&A 생성 중 오류가 발생했습니다: {type(exc).__name__}"
