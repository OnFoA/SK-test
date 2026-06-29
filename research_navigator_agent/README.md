# Research Navigator Agent

키워드를 입력하면 관련 논문을 최소 30개 이상 찾는 것을 목표로 검색하고, 연구 트렌드와 논문/지식 관계망을 시각화한 뒤, 선택한 논문을 1-page summary로 정리하는 Streamlit 기반 AI Agent입니다.

## 주요 기능

- 관심 키워드 기반 논문 검색
- 최소 30개 이상 논문 수집 목표. 신생 분야는 가능한 범위까지 수집
- OpenAlex, Semantic Scholar, arXiv, Crossref 다중 소스 검색
- DOI/제목 기반 중복 제거
- 관련도, 최신성, 인용 수, Open Access 여부 기반 랭킹
- 연도별 논문 수 시각화
- 방법론 변화 시각화
- 핵심 키워드 heatmap
- 방법론 흐름 Sankey Diagram
- 논문·키워드·방법론 관계망 Research Knowledge Map
- 논문 카드 클릭 시 1-page summary 생성
- 선택 논문 기반 Q&A

## 로컬 실행

```bash
cd research_navigator_agent
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

브라우저에서 `http://localhost:8501`을 열면 됩니다.

## LLM 요약 설정

LLM API 키가 없어도 논문 검색, 트렌드, 관계망, 초록/메타데이터 기반 간이 요약은 동작합니다.
정밀한 1-page summary와 Q&A를 사용하려면 Streamlit secrets에 다음 값을 설정하세요.

```toml
OPENAI_API_KEY = "your_api_key"
OPENAI_MODEL = "gpt-4o-mini"
```

선택적으로 다음도 설정할 수 있습니다.

```toml
S2_API_KEY = "your_semantic_scholar_api_key"
CONTACT_EMAIL = "your_email@example.com"
```

## Streamlit Community Cloud 배포

1. 이 폴더 전체를 GitHub repository로 업로드합니다.
2. Streamlit Community Cloud에 접속합니다.
3. `New app`을 누릅니다.
4. GitHub repository를 선택합니다.
5. Main file path에 `app.py`를 입력합니다.
6. App URL에 원하는 subdomain을 입력합니다. 예: `research-navigator-agent`
7. Secrets에 필요한 API 키를 입력합니다.
8. Deploy를 누릅니다.
9. 생성된 `https://<subdomain>.streamlit.app` 주소를 과제의 Agent URL에 제출합니다.

## 과제 양식용 문장

### 에이전트 이름

Research Navigator Agent

### 에이전트 소개

Research Navigator Agent는 사용자가 관심 키워드를 입력하면 관련 논문을 최소 30개 이상 찾는 것을 목표로 검색하고, 검색된 논문들의 연도별 흐름, 방법론 변화, 핵심 키워드 변화, 논문 간 관계망을 시각화해주는 AI Agent입니다. 사용자는 연구 분야의 전체 흐름을 먼저 파악한 뒤, 관계망이나 논문 목록에서 관심 있는 논문을 클릭하여 연구 문제, 핵심 기여, 방법론, 실험 결과, 한계점이 포함된 1-page summary를 확인할 수 있습니다.

### AS-IS

새로운 연구 분야를 공부하려면 사용자가 직접 키워드를 검색하고, 논문을 하나씩 열어 초록과 본문을 읽어야 합니다. 어떤 논문이 핵심 논문인지, 어떤 방법론이 과거에 많이 사용되었고 최근에는 어떤 방식으로 변화했는지 파악하려면 많은 시간이 필요합니다. 또한 논문들 사이의 인용 관계나 주제 관계를 한눈에 보기 어렵습니다.

### TO-BE

사용자가 관심 키워드만 입력하면 Agent가 관련 논문을 최소 30개 이상 찾는 것을 목표로 검색하고, 논문 목록을 관련도·최신성·인용 수 기준으로 정리합니다. 또한 연도별 논문 수, 방법론 변화, 핵심 키워드 변화, 논문 간 관계망을 시각화하여 해당 분야의 연구 흐름을 한눈에 보여줍니다. 사용자는 관계망에서 특정 논문을 클릭해 상세 1-page summary를 확인하고, 후속 질문을 통해 논문 이해를 확장할 수 있습니다.

### 사용 Tool

- Streamlit
- Python
- OpenAlex API
- Semantic Scholar API
- arXiv API
- Crossref REST API
- Plotly
- NetworkX
- PyVis
- LLM API, 선택 사항

## 주의 사항

- 공개 API 응답 상태와 rate limit에 따라 검색량이 달라질 수 있습니다.
- 유료 논문 전문은 우회하지 않습니다. Open Access PDF가 있는 경우에만 PDF 기반 분석을 시도합니다.
- 방법론 변화와 Sankey Diagram은 검색된 논문 메타데이터 기반의 탐색적 추정입니다.
