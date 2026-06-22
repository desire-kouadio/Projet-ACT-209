import json
from pathlib import Path
from dataclasses import dataclass, asdict

from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    assureur: str
    type_contrat: str
    strategy: str
    chunk_size: int
    chunk_index: int

    def to_dict(self) -> dict:
        return asdict(self)


def chunk_fixed(text: str, doc_id: str, assureur: str, type_contrat: str,
                chunk_size: int = 512, overlap: int = 50) -> list[Chunk]:
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
    )
    texts = splitter.split_text(text)
    return [
        Chunk(
            chunk_id=f"{doc_id}_fixed_{i}",
            doc_id=doc_id,
            text=t,
            assureur=assureur,
            type_contrat=type_contrat,
            strategy="fixed",
            chunk_size=chunk_size,
            chunk_index=i,
        )
        for i, t in enumerate(texts)
    ]


def chunk_recursive(text: str, doc_id: str, assureur: str, type_contrat: str,
                    chunk_size: int = 512, overlap: int = 50) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " "],
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
    )
    texts = splitter.split_text(text)
    return [
        Chunk(
            chunk_id=f"{doc_id}_recursive_{i}",
            doc_id=doc_id,
            text=t,
            assureur=assureur,
            type_contrat=type_contrat,
            strategy="recursive",
            chunk_size=chunk_size,
            chunk_index=i,
        )
        for i, t in enumerate(texts)
    ]


def chunk_document(text: str, doc_id: str, assureur: str, type_contrat: str,
                   strategy: str = "recursive", chunk_size: int = 512,
                   overlap: int = 50) -> list[Chunk]:
    if strategy == "fixed":
        return chunk_fixed(text, doc_id, assureur, type_contrat, chunk_size, overlap)
    elif strategy == "recursive":
        return chunk_recursive(text, doc_id, assureur, type_contrat, chunk_size, overlap)
    else:
        raise ValueError(f"Stratégie inconnue: {strategy}")


def save_chunks(chunks: list[Chunk], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    print(f"Sauvegardé {len(chunks)} chunks dans {output_path}")


def load_chunks(input_path: Path) -> list[Chunk]:
    chunks = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            chunks.append(Chunk(**data))
    return chunks
