"""Script d'indexation : extraction PDF → preprocessing → chunking → embedding → ChromaDB."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings
from src.data.pdf_extractor import extract_all_pdfs, save_documents
from src.data.preprocessor import preprocess
from src.data.chunker import chunk_document, save_chunks, Chunk
from src.data.quality_check import check_quality, print_quality_report
from src.embeddings.embedding_manager import EmbeddingManager
from src.vectorstore.chroma_store import ChromaStore


METADATA_MAP = {
    "maaf_mrh.pdf": {"assureur": "MAAF", "type_contrat": "mrh"},
    "macsf_mrh.pdf": {"assureur": "MACSF", "type_contrat": "mrh"},
    "harmonie_mrh.pdf": {"assureur": "Harmonie Mutuelle", "type_contrat": "mrh"},
    "areas_mrh.pdf": {"assureur": "Aréas Assurances", "type_contrat": "mrh"},
    "macif_auto.pdf": {"assureur": "MACIF", "type_contrat": "auto"},
    "maif_auto.pdf": {"assureur": "MAIF", "type_contrat": "auto"},
    "axa_sante.pdf": {"assureur": "AXA", "type_contrat": "sante"},
}


def main():
    print("=" * 60)
    print("ÉTAPE 1 — Extraction des PDFs")
    print("=" * 60)

    raw_dir = settings.DATA_RAW
    if not raw_dir.exists() or not list(raw_dir.glob("*.pdf")):
        print(f"Aucun PDF trouvé dans {raw_dir}")
        print("Placez vos PDFs de conditions générales dans ce dossier.")
        print("Puis mettez à jour METADATA_MAP dans ce script.")
        return

    documents = extract_all_pdfs(raw_dir, METADATA_MAP)
    save_documents(documents, settings.DATA_PROCESSED / "documents.jsonl")

    print("\n" + "=" * 60)
    print("ÉTAPE 2 — Contrôle qualité")
    print("=" * 60)
    stats = check_quality(documents)
    print_quality_report(stats)

    print("\n" + "=" * 60)
    print("ÉTAPE 3 — Prétraitement et chunking")
    print("=" * 60)
    all_chunks: list[Chunk] = []
    for doc in documents:
        cleaned_text = preprocess(doc.text)
        chunks = chunk_document(
            text=cleaned_text,
            doc_id=doc.id,
            assureur=doc.assureur,
            type_contrat=doc.type_contrat,
            strategy="recursive",
            chunk_size=settings.DEFAULT_CHUNK_SIZE,
            overlap=settings.DEFAULT_CHUNK_OVERLAP,
        )
        all_chunks.extend(chunks)
        print(f"  {doc.id}: {len(chunks)} chunks")

    save_chunks(all_chunks, settings.DATA_CHUNKS / "chunks_recursive_512.jsonl")
    print(f"\nTotal: {len(all_chunks)} chunks")

    print("\n" + "=" * 60)
    print("ÉTAPE 4 — Embedding et indexation")
    print("=" * 60)
    embedding_manager = EmbeddingManager(model_name=settings.DEFAULT_EMBEDDING_MODEL)
    texts = [c.text for c in all_chunks]
    print(f"Calcul des embeddings pour {len(texts)} chunks...")
    embeddings = embedding_manager.embed(texts)

    store = ChromaStore(persist_dir=settings.CHROMA_DB_PATH)
    store.reset()
    store.add_chunks(all_chunks, embeddings.tolist())

    print(f"\nIndexation terminée. {store.count()} chunks dans ChromaDB.")
    print("Lancez l'app : streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
