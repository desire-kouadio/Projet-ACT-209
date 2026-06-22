import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.generation.rag_chain import RAGChain


def run_sensitivity_topk(rag_chain: RAGChain, questions: list[dict],
                         k_values: list[int] = None,
                         model: str = "gpt-4o-mini") -> pd.DataFrame:
    if k_values is None:
        k_values = [1, 3, 5, 7, 10]
    results = []
    for k in k_values:
        for q in tqdm(questions, desc=f"top_k={k}"):
            resp = rag_chain.query(q["question"], model=model, top_k=k)
            results.append({
                "question": q["question"],
                "top_k": k,
                "latency_ms": resp.latency_ms,
                "tokens_total": resp.tokens_input + resp.tokens_output,
                "answer_length": len(resp.answer),
                "num_sources": len(resp.sources),
                "avg_retrieval_score": sum(resp.retrieval_scores) / max(len(resp.retrieval_scores), 1),
            })
    return pd.DataFrame(results)


def run_sensitivity_temperature(rag_chain: RAGChain, questions: list[dict],
                                temperatures: list[float] = None,
                                model: str = "gpt-4o-mini",
                                repeats: int = 3) -> pd.DataFrame:
    if temperatures is None:
        temperatures = [0.0, 0.3, 0.5, 0.7, 1.0]
    results = []
    for temp in temperatures:
        for q in tqdm(questions, desc=f"temp={temp}"):
            for r in range(repeats):
                resp = rag_chain.query(q["question"], model=model, temperature=temp)
                results.append({
                    "question": q["question"],
                    "temperature": temp,
                    "repeat": r,
                    "answer": resp.answer,
                    "latency_ms": resp.latency_ms,
                    "answer_length": len(resp.answer),
                })
    return pd.DataFrame(results)


def run_sensitivity_models(rag_chain: RAGChain, questions: list[dict],
                           models: list[str] = None) -> pd.DataFrame:
    if models is None:
        models = ["gpt-4o-mini", "claude-haiku-4-5-20251001"]
    results = []
    for model in models:
        for q in tqdm(questions, desc=f"model={model}"):
            try:
                resp = rag_chain.query(q["question"], model=model)
                results.append({
                    "question": q["question"],
                    "model": model,
                    "answer": resp.answer,
                    "latency_ms": resp.latency_ms,
                    "tokens_input": resp.tokens_input,
                    "tokens_output": resp.tokens_output,
                    "answer_length": len(resp.answer),
                })
            except Exception as e:
                results.append({
                    "question": q["question"],
                    "model": model,
                    "answer": f"ERREUR: {e}",
                    "latency_ms": 0,
                    "tokens_input": 0,
                    "tokens_output": 0,
                    "answer_length": 0,
                })
    return pd.DataFrame(results)


def load_eval_questions(eval_path: Path) -> list[dict]:
    with open(eval_path, "r", encoding="utf-8") as f:
        return json.load(f)
