from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

KOREAN_TERM_MAP = {
    "인공지능": "artificial intelligence",
    "생성형": "generative",
    "생성형 ai": "generative ai",
    "논문": "paper",
    "요약": "summarization",
    "추천": "recommendation",
    "검색": "retrieval search",
    "자연어처리": "natural language processing",
    "컴퓨터비전": "computer vision",
    "강화학습": "reinforcement learning",
    "딥러닝": "deep learning",
    "머신러닝": "machine learning",
    "기계학습": "machine learning",
    "에이전트": "agent",
    "멀티에이전트": "multi-agent",
    "도구사용": "tool use",
    "계획": "planning",
    "메모리": "memory",
    "검색증강생성": "retrieval augmented generation",
    "검색 증강 생성": "retrieval augmented generation",
    "의료": "healthcare medical",
    "교육": "education learning",
    "금융": "finance financial",
    "로봇": "robotics",
    "추천시스템": "recommender system",
    "지식그래프": "knowledge graph",
    "그래프": "graph",
    "시계열": "time series",
    "분류": "classification",
    "예측": "prediction forecasting",
    "최적화": "optimization",
}

STOPWORDS = set(
    """
    a about above after again against all also am an and any are as at be because been before being below between both but by can cannot could did do does doing down during each few for from further had has have having he her here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not of off on once only or other our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under until up very was we were what when where which while who whom why will with would you your yours yourself yourselves
    ability able across action activities actual actually address advanced algorithm algorithms analysis approach approaches architecture based baseline benchmarks case cases challenge challenges changes compare comparison components conclusion current data dataset datasets deep design different discussion effect effects evaluation experiment experimental experiments findings framework future general generation graph high human important improve improved improvement information key knowledge language large learning limitations literature machine main method methods model models multi network neural new novel object objective paper papers performance present previous problem problems proposed provides question related research result results review section significant similar solution state study studies system systems task tasks technique techniques temporal time tool tools training use used uses using various work works
    """.split()
)

METHOD_PATTERNS: List[Tuple[str, List[str]]] = [
    ("Survey / Review", ["survey", "review", "tutorial", "taxonomy", "systematic literature"]),
    ("Benchmark / Evaluation", ["benchmark", "evaluation", "leaderboard", "dataset", "metric", "testbed"]),
    ("Multi-agent System", ["multi-agent", "multiagent", "multiple agents", "agent collaboration", "agent society"]),
    ("LLM Agent / Tool Use", ["llm agent", "language agent", "large language model agent", "tool use", "tool-using", "autonomous agent", "function calling", "planning agent"]),
    ("RAG / Retrieval", ["retrieval augmented", "retrieval-augmented", "rag", "retriever", "dense retrieval", "vector database", "knowledge retrieval"]),
    ("Transformer / Foundation Model", ["transformer", "large language model", "llm", "foundation model", "pre-trained", "pretrained", "gpt", "bert"]),
    ("Deep Learning", ["deep learning", "neural network", "cnn", "rnn", "lstm", "gan", "autoencoder", "diffusion"]),
    ("Reinforcement Learning", ["reinforcement learning", "policy gradient", "q-learning", "reward", "rlhf", "markov decision"]),
    ("Graph / Knowledge Graph", ["knowledge graph", "graph neural", "gnn", "node embedding", "graph embedding", "graph-based"]),
    ("Classical ML / Statistical", ["support vector", "svm", "random forest", "bayesian", "logistic regression", "decision tree", "statistical model"]),
    ("Rule-based / Expert System", ["rule-based", "expert system", "heuristic", "symbolic", "ontology-based"]),
]


def clean_text(text: Optional[str]) -> str:
    if not text:
        return ""
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_title(title: str) -> str:
    title = unicodedata.normalize("NFKD", title or "").lower()
    title = re.sub(r"[^a-z0-9가-힣]+", " ", title)
    title = re.sub(r"\s+", " ", title).strip()
    return title


def make_slug(text: str, max_len: int = 64) -> str:
    text = normalize_title(text)
    text = re.sub(r"\s+", "-", text)
    return text[:max_len].strip("-") or "paper"


def contains_korean(text: str) -> bool:
    return bool(re.search(r"[가-힣]", text or ""))


def translate_known_korean_terms(query: str) -> str:
    q = (query or "").lower().strip()
    translated_parts: List[str] = []
    for ko, en in KOREAN_TERM_MAP.items():
        if ko in q:
            translated_parts.append(en)
    return " ".join(dict.fromkeys(translated_parts))


def split_user_terms(query: str) -> List[str]:
    parts = re.split(r"[,;\n]+", query or "")
    terms = [p.strip() for p in parts if p.strip()]
    if not terms and query.strip():
        terms = [query.strip()]
    return terms


def tokenize(text: str, min_len: int = 3) -> List[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_\-]+", (text or "").lower())
    cleaned = []
    for tok in tokens:
        tok = tok.strip("-_")
        if len(tok) < min_len:
            continue
        if tok in STOPWORDS:
            continue
        if tok.isdigit():
            continue
        cleaned.append(tok)
    return cleaned


def top_keywords(texts: Sequence[str], top_n: int = 12) -> List[str]:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(tokenize(text))
    return [term for term, _ in counter.most_common(top_n)]


def extract_paper_keywords(title: str, abstract: str, top_n: int = 5) -> List[str]:
    text = f"{title} {abstract}"
    return top_keywords([text], top_n=top_n)


def assign_method_family(title: str, abstract: str) -> str:
    text = f"{title} {abstract}".lower()
    scores: Dict[str, int] = {}
    for label, patterns in METHOD_PATTERNS:
        score = 0
        for pat in patterns:
            if pat in text:
                score += 2 if " " in pat or "-" in pat else 1
        if score:
            scores[label] = score
    if not scores:
        return "Other"
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[0][0]


def classify_paper_type(title: str, year: Optional[int], citation_count: int, current_year: int) -> str:
    title_l = (title or "").lower()
    if any(word in title_l for word in ["survey", "review", "taxonomy", "systematic literature"]):
        return "Survey / Review"
    if year and year >= current_year - 1:
        return "Recent Paper"
    if citation_count >= 300:
        return "Highly Cited"
    if year and year < current_year - 5 and citation_count >= 80:
        return "Background / Foundational"
    return "Core Paper"


def lexical_relevance_score(query: str, title: str, abstract: str, topics: Iterable[str]) -> float:
    terms = tokenize(query, min_len=2)
    if not terms:
        return 0.0
    title_l = (title or "").lower()
    abstract_l = (abstract or "").lower()
    topics_l = " ".join(topics or []).lower()
    score = 0.0
    for term in terms:
        if term in title_l:
            score += 4.0
        if term in abstract_l:
            score += 1.0
        if term in topics_l:
            score += 2.0
    phrase = (query or "").lower().strip()
    if len(phrase) >= 5:
        if phrase in title_l:
            score += 6.0
        if phrase in abstract_l:
            score += 2.0
    return score


def jaccard_similarity(a: str, b: str) -> float:
    ta = set(tokenize(a))
    tb = set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))
