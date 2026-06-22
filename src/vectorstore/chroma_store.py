from pathlib import Path

import chromadb

from src.data.chunker import Chunk


class ChromaStore:
    def __init__(self, persist_dir: Path, collection_name: str = "assurance_docs"):
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        try:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception:
            import shutil
            shutil.rmtree(persist_dir, ignore_errors=True)
            self.client = chromadb.PersistentClient(path=str(persist_dir))
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "assureur": c.assureur,
                    "type_contrat": c.type_contrat,
                    "strategy": c.strategy,
                    "chunk_size": c.chunk_size,
                    "chunk_index": c.chunk_index,
                }
                for c in chunks
            ],
        )
        print(f"Ajouté {len(chunks)} chunks à la collection '{self.collection.name}'")

    def query(self, query_embedding: list[float], top_k: int = 5,
              where: dict | None = None) -> dict:
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        return self.collection.query(**kwargs)

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"},
        )
