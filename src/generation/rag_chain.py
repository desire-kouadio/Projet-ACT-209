import time
from dataclasses import dataclass, field

from src.retrieval.retriever import Retriever, RetrievalResult
from src.generation.prompt_templates import build_messages
from src.generation.llm_factory import call_llm


@dataclass
class RAGResponse:
    answer: str
    sources: list[dict]
    retrieval_scores: list[float]
    model: str
    tokens_input: int
    tokens_output: int
    latency_ms: float
    top_k: int
    temperature: float


class RAGChain:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    def query(self, question: str, model: str = "gpt-4o-mini",
              top_k: int = 5, temperature: float = 0.3,
              type_contrat: str | None = None) -> RAGResponse:
        start = time.perf_counter()

        retrieval = self.retriever.retrieve(question, top_k=top_k, type_contrat=type_contrat)

        if not retrieval.texts:
            return RAGResponse(
                answer="Aucun document pertinent trouvé dans la base de connaissances.",
                sources=[],
                retrieval_scores=[],
                model=model,
                tokens_input=0,
                tokens_output=0,
                latency_ms=(time.perf_counter() - start) * 1000,
                top_k=top_k,
                temperature=temperature,
            )

        messages = build_messages(question, retrieval.texts, retrieval.metadatas, retrieval.scores)
        llm_result = call_llm(messages, model=model, temperature=temperature)

        latency_ms = (time.perf_counter() - start) * 1000

        sources = [
            {
                "text": text,
                "score": score,
                **meta,
            }
            for text, score, meta in zip(retrieval.texts, retrieval.scores, retrieval.metadatas)
        ]

        return RAGResponse(
            answer=llm_result["content"],
            sources=sources,
            retrieval_scores=retrieval.scores,
            model=llm_result["model"],
            tokens_input=llm_result["tokens_input"],
            tokens_output=llm_result["tokens_output"],
            latency_ms=latency_ms,
            top_k=top_k,
            temperature=temperature,
        )
