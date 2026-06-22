import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.generation.rag_chain import RAGChain
from src.evaluation.llm_judge import evaluate_with_judge


def run_full_evaluation(rag_chain: RAGChain, eval_path: Path,
                        models: list[str] = None,
                        top_k: int = 5) -> pd.DataFrame:
    if models is None:
        models = ["gpt-4o-mini", "claude-haiku-4-5-20251001"]

    with open(eval_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    results = []
    for model in models:
        print(f"\nÉvaluation avec {model}...")
        for q in tqdm(questions):
            try:
                resp = rag_chain.query(q["question"], model=model, top_k=top_k)
                source_texts = [s["text"] for s in resp.sources]

                judge_scores = evaluate_with_judge(
                    question=q["question"],
                    answer=resp.answer,
                    sources=source_texts,
                    reference=q.get("ground_truth", ""),
                )

                results.append({
                    "question": q["question"],
                    "contract_type": q.get("contract_type", ""),
                    "difficulty": q.get("difficulty", ""),
                    "model": model,
                    "answer": resp.answer,
                    "latency_ms": resp.latency_ms,
                    "tokens_input": resp.tokens_input,
                    "tokens_output": resp.tokens_output,
                    "num_sources": len(resp.sources),
                    "avg_retrieval_score": sum(resp.retrieval_scores) / max(len(resp.retrieval_scores), 1),
                    "faithfulness": judge_scores.get("faithfulness", 0),
                    "relevancy": judge_scores.get("relevancy", 0),
                    "completeness": judge_scores.get("completeness", 0),
                    "insurance_accuracy": judge_scores.get("insurance_accuracy", 0),
                    "judge_justification": judge_scores.get("justification", ""),
                })
            except Exception as e:
                print(f"\n  Erreur avec {model}: {e}")
                print(f"  Modèle {model} ignoré.")
                break

    df = pd.DataFrame(results)
    return df
