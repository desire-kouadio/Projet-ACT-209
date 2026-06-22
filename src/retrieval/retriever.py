from dataclasses import dataclass

from src.embeddings.embedding_manager import EmbeddingManager
from src.vectorstore.chroma_store import ChromaStore


@dataclass
class RetrievalResult:
    texts: list[str]
    scores: list[float]
    metadatas: list[dict]


class Retriever:
    def __init__(self, store: ChromaStore, embedding_manager: EmbeddingManager):
        self.store = store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 5,
                 type_contrat: str | None = None) -> RetrievalResult:
        query_embedding = self.embedding_manager.embed_query(query).tolist()

        where = None
        if type_contrat and type_contrat != "Tous":
            where = {"type_contrat": type_contrat}

        results = self.store.query(query_embedding, top_k=top_k, where=where)

        texts = results["documents"][0] if results["documents"] else []
        distances = results["distances"][0] if results["distances"] else []
        metadatas = results["metadatas"][0] if results["metadatas"] else []

        scores = [1 - d for d in distances]

        return RetrievalResult(texts=texts, scores=scores, metadatas=metadatas)
