"""요람(학사 편람) 조항을 HuggingFace 임베딩 + ChromaDB(In-Memory)로 인덱싱/검색하는 RAG 엔진.

임베딩 모델: jhgan/ko-sroberta-multitask (한국어 문장 임베딩, 완전 무료/로컬 실행)
벡터스토어: Chroma (persist_directory를 지정하지 않으면 메모리에만 존재, 프로세스 종료 시 소멸)

backend 패키지의 일부이므로 단독 스크립트(`python rag_engine.py`)로는 실행할 수 없고,
프로젝트 루트에서 `python -m backend.rag_engine`으로 실행해야 한다.
"""

from __future__ import annotations

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

from .rules_data import CATALOG_CHUNKS

EMBEDDING_MODEL_NAME = "jhgan/ko-sroberta-multitask"
COLLECTION_NAME = "gradumate_catalog"


class CatalogRAGEngine:
    """요람 조항 청크를 임베딩하여 인메모리 Chroma 컬렉션에 인덱싱하고 유사도 검색을 제공한다."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        self.vectorstore: Chroma | None = None

    def build_index(self, chunks: list[dict] | None = None) -> None:
        """요람 조항 청크 리스트를 Document로 변환해 인메모리 Chroma 컬렉션을 새로 만든다."""
        chunks = chunks if chunks is not None else CATALOG_CHUNKS
        documents = [
            Document(
                page_content=chunk["text"],
                metadata={"chunk_id": chunk["chunk_id"], "category": chunk["category"]},
            )
            for chunk in chunks
        ]
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=COLLECTION_NAME,
            # 코사인 거리로 명시해야 search_with_similarity()의 %가 의미있는 값이 된다.
            # (기본값인 l2 거리로는 0~100% 유사도로 곧바로 환산할 수 없다.)
            collection_metadata={"hnsw:space": "cosine"},
        )

    def search(self, query: str, k: int = 3) -> list[Document]:
        """질의와 유사한 요람 조항 청크 상위 k개를 반환한다."""
        if self.vectorstore is None:
            raise RuntimeError("인덱스가 아직 생성되지 않았습니다. build_index()를 먼저 호출하세요.")
        return self.vectorstore.similarity_search(query, k=k)

    def search_with_score(self, query: str, k: int = 3) -> list[tuple[Document, float]]:
        """질의와 유사한 요람 조항 청크 상위 k개를 (문서, 코사인 거리) 튜플로 반환한다."""
        if self.vectorstore is None:
            raise RuntimeError("인덱스가 아직 생성되지 않았습니다. build_index()를 먼저 호출하세요.")
        return self.vectorstore.similarity_search_with_score(query, k=k)

    def search_with_similarity(self, query: str, k: int = 3) -> list[dict]:
        """검색 결과를 (문서, 실측 코사인 유사도 %) 형태로 반환한다.

        similarity = (1 - 코사인 거리) * 100, 0~100 범위로 clamp. 프론트엔드의
        "Vector Similarity" 배지는 이 값을 그대로 표시하는 실측치다 (임의 고정값 아님).
        """
        results = self.search_with_score(query, k=k)
        output = []
        for document, distance in results:
            similarity_pct = max(0.0, min(100.0, (1 - distance) * 100))
            output.append({"document": document, "similarity": round(similarity_pct, 1)})
        return output


if __name__ == "__main__":
    engine = CatalogRAGEngine()
    engine.build_index()
    for doc in engine.search("졸업하려면 총 몇 학점을 들어야 해?", k=2):
        print(f"[{doc.metadata['category']}] {doc.page_content}")
