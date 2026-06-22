"""Script d'évaluation complète : 3 modèles × 50 questions + LLM-as-a-Judge."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings
from src.embeddings.embedding_manager import EmbeddingManager
from src.vectorstore.chroma_store import ChromaStore
from src.retrieval.retriever import Retriever
from src.generation.rag_chain import RAGChain
from src.evaluation.eval_runner import run_full_evaluation


def main():
    embedding_manager = EmbeddingManager(model_name=settings.DEFAULT_EMBEDDING_MODEL)
    store = ChromaStore(persist_dir=settings.CHROMA_DB_PATH)

    if store.count() == 0:
        print("Aucun document indexé. Lancez d'abord: python scripts/index_documents.py")
        return

    print(f"{store.count()} chunks disponibles dans ChromaDB.")

    retriever = Retriever(store=store, embedding_manager=embedding_manager)
    rag_chain = RAGChain(retriever=retriever)

    eval_path = settings.DATA_EVAL / "eval_dataset.json"
    if not eval_path.exists():
        print(f"Dataset d'évaluation introuvable: {eval_path}")
        return

    print("Lancement de l'évaluation complète...")
    df = run_full_evaluation(
        rag_chain=rag_chain,
        eval_path=eval_path,
        models=["gpt-4o-mini", "claude-haiku-4-5-20251001"],
        top_k=5,
    )

    output_path = settings.DATA_EVAL / "eval_results.csv"
    df.to_csv(output_path, index=False)
    print(f"\nRésultats sauvegardés dans {output_path}")

    print("\n" + "=" * 60)
    print("RÉSUMÉ PAR MODÈLE")
    print("=" * 60)
    summary = df.groupby("model")[
        ["faithfulness", "relevancy", "completeness", "insurance_accuracy", "latency_ms"]
    ].mean().round(2)
    print(summary.to_string())


if __name__ == "__main__":
    main()
