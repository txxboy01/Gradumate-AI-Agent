"""GraduMate SCNU FastAPI 서버 - 국립순천대학교 학사규정 RAG 챗봇.

파이프라인 (POST /api/chat 단일 엔드포인트):
  0. 프론트가 최근 대화 턴들을 함께 보내면(history), 직전 사용자 발화를 검색 쿼리에 합쳐서
     "그럼 전공필수는 몇 개야?" 같은 학과명 없는 후속 질문도 맥락을 이어받게 한다.
  1. ChromaDB 벡터 검색으로 질문과 관련된 편람 조항 후보를 추출한다 (실측 코사인 유사도 포함).
     질문에 학과명(인공지능공학부/전기공학과/전자공학과)이 있으면 그 학과 조항을 우선
     노출하도록 재정렬한다 - 표시되는 유사도 값 자체는 건드리지 않는다.
  2. 검색된 조항 + 이전 대화 턴을 함께 LLM(로컬 Ollama 또는 배포용 Groq, LLM_PROVIDER로 전환)에
     전달해 맥락을 유지한 답변을 생성한다.
  3. LLM 호출이 실패해도 검색된 조항(citations)은 항상 반환한다 - 답변 생성만 실패할 뿐
     "근거를 찾는 것" 자체는 결정론적 벡터 검색이라 항상 성공한다.

프로젝트 루트(backend/의 상위 디렉터리)에서 실행:
    python -m uvicorn backend.main:app --reload
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .rag_engine import EMBEDDING_MODEL_NAME, CatalogRAGEngine
from .rules_data import CATALOG_SOURCE

logger = logging.getLogger("gradumate")

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "ollama")
OLLAMA_MODEL = "llama3.1"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

if LLM_PROVIDER == "groq":
    from groq import Groq

    _groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
else:
    import ollama

TOP_K = 5
CANDIDATE_K = 12
MIN_RELEVANT_SIMILARITY = 20.0
DEPARTMENT_NAMES = ["인공지능공학부", "전기공학과", "전자공학과"]
MAX_HISTORY_MESSAGES = 6

GREETING_ANSWER = (
    "안녕하세요! 국립순천대학교 2023학년도 교육과정 편람 기반 학사규정 챗봇입니다. "
    "교양 이수학점, 전공필수, 캡스톤디자인, 대체교과목 등 학사규정에 대해 구체적으로 "
    "질문해주시면 관련 조항을 찾아 답변해드릴게요."
)

FALLBACK_ANSWER = (
    "죄송합니다, 지금 AI 답변 생성에 실패했습니다 "
    f"({'Groq API 호출 실패 - 키/한도를 확인해주세요' if LLM_PROVIDER == 'groq' else f'Ollama 서버가 꺼져 있거나 {OLLAMA_MODEL} 모델이 설치되지 않았을 수 있습니다'}). "
    "아래 검색된 편람 조항을 직접 참고해주세요."
)

SYSTEM_PROMPT = (
    "당신은 국립순천대학교 2023학년도 교육과정 편람을 근거로 안내하는 AI 학사규정 어드바이저입니다. "
    "반드시 아래 [참고 조항]에 있는 내용만 근거로 답변하세요. [참고 조항] 중 질문과 관련된 문장이 "
    "하나라도 있으면 - 질문에 쓰인 단어와 정확히 똑같지 않아도, 같은 주제를 다루는 문장이면 - "
    "그 내용을 반드시 답변에 포함하세요. 예를 들어 질문이 특정 과목명을 지목했는데 그 이름의 "
    "과목은 없더라도 [참고 조항]에 가장 가까운 실제 과목이나 대안이 나와 있다면, '그 이름의 "
    "과목은 없다'로 끝내지 말고 그 실제 정보까지 답하세요. 질문의 일부만 확인된다면 확인되는 "
    "부분은 답변하고, 확인되지 않는 나머지만 콕 집어 \"~에 대한 조항은 찾지 못했습니다\"라고 "
    "밝히세요. [참고 조항] 전체를 읽어도 질문과 조금이라도 관련된 내용이 전혀 없을 때만 "
    "\"편람에서 관련 조항을 찾지 못했습니다\"라고 답하세요. 추측하거나 지어내지 말고, 답변은 "
    "친절하고 간결한 한국어 문장으로 작성하세요."
)

catalog_rag_engine = CatalogRAGEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    catalog_rag_engine.build_index()
    yield


app = FastAPI(title="GraduMate SCNU API", version="3.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------------------------------
# [추가된 부분] 정적 파일 및 메인 화면(루트 /) 마운트
# ----------------------------------------------------
if os.path.exists("frontend"):
    app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")


@app.get("/")
def read_root():
    """브라우저로 서버 기본 주소 접속 시 챗봇 UI HTML을 띄운다."""
    # 1. frontend 폴더 안에 index.html이 있는 경우
    if os.path.exists("frontend/index.html"):
        return FileResponse("frontend/index.html")
    # 2. 최상위 루트에 index.html이 있는 경우
    elif os.path.exists("index.html"):
        return FileResponse("index.html")
    # 3. 발표자료 파일이 있는 경우
    elif os.path.exists("presentation_3_2_2.html"):
        return FileResponse("presentation_3_2_2.html")
    return {"message": "GraduMate Backend Running (No index.html found)"}


@app.get("/presentation")
def read_presentation():
    """발표자료 슬라이드 바로가기"""
    if os.path.exists("presentation_3_2_2.html"):
        return FileResponse("presentation_3_2_2.html")
    return {"message": "Presentation file not found"}
# ----------------------------------------------------


class ChatTurn(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatTurn] = []


class ChatResponse(BaseModel):
    answer: str
    citations: list[dict]


def _build_retrieval_query(message: str, history: list[ChatTurn]) -> str:
    prior_user_messages = [turn.content for turn in history if turn.role == "user"]
    if not prior_user_messages:
        return message
    return f"{prior_user_messages[-1]} {message}"


def _build_messages(question: str, history: list[ChatTurn], search_results: list[dict]) -> list[dict]:
    context = "\n\n".join(
        f"[{item['document'].metadata['category']}] {item['document'].page_content}"
        for item in search_results
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history[-MAX_HISTORY_MESSAGES:]:
        messages.append({"role": turn.role, "content": turn.content})
    messages.append({"role": "user", "content": f"[참고 조항]\n{context}\n\n[질문]\n{question}"})
    return messages


def _call_ollama(question: str, history: list[ChatTurn], search_results: list[dict]) -> str | None:
    messages = _build_messages(question, history, search_results)
    try:
        if LLM_PROVIDER == "groq":
            response = _groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=0,
            )
            return response.choices[0].message.content.strip()
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            options={"temperature": 0},
        )
        return response["message"]["content"].strip()
    except Exception as exc:
        logger.warning("LLM 호출 실패(%s), fallback 답변으로 대체합니다: %s", LLM_PROVIDER, exc)
        return None


def _search_relevant_chunks(question: str) -> list[dict]:
    candidates = catalog_rag_engine.search_with_similarity(question, k=CANDIDATE_K)
    mentioned = [name for name in DEPARTMENT_NAMES if name in question]

    if mentioned:
        def is_other_department(item: dict) -> bool:
            category = item["document"].metadata["category"]
            mentions_any_department = any(name in category for name in DEPARTMENT_NAMES)
            mentions_target_department = any(name in category for name in mentioned)
            return mentions_any_department and not mentions_target_department

        candidates = [item for item in candidates if not is_other_department(item)]

    candidates.sort(key=lambda item: item["similarity"], reverse=True)
    return candidates[:TOP_K]


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    retrieval_query = _build_retrieval_query(request.message, request.history)
    search_results = _search_relevant_chunks(retrieval_query)

    best_similarity = max((item["similarity"] for item in search_results), default=0.0)
    if best_similarity < MIN_RELEVANT_SIMILARITY:
        return ChatResponse(answer=GREETING_ANSWER, citations=[])

    citations = [
        {
            "chunk_id": item["document"].metadata["chunk_id"],
            "category": item["document"].metadata["category"],
            "text": item["document"].page_content,
            "similarity": item["similarity"],
            "embedding_model": EMBEDDING_MODEL_NAME,
            "source": CATALOG_SOURCE,
        }
        for item in search_results
    ]

    answer = _call_ollama(request.message, request.history, search_results) or FALLBACK_ANSWER

    return ChatResponse(answer=answer, citations=citations)