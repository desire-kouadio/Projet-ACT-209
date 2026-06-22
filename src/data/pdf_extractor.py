import json
from pathlib import Path
from dataclasses import dataclass, asdict

import pdfplumber


@dataclass
class ExtractedDocument:
    id: str
    source: str
    assureur: str
    type_contrat: str
    num_pages: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def extract_pdf(pdf_path: Path, assureur: str, type_contrat: str) -> ExtractedDocument:
    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text)

    full_text = "\n\n".join(pages_text)
    return ExtractedDocument(
        id=pdf_path.stem,
        source=pdf_path.name,
        assureur=assureur,
        type_contrat=type_contrat,
        num_pages=len(pages_text),
        text=full_text,
    )


def extract_all_pdfs(raw_dir: Path, metadata_map: dict[str, dict]) -> list[ExtractedDocument]:
    """Extract all PDFs from raw_dir.

    metadata_map: {filename: {"assureur": ..., "type_contrat": ...}}
    """
    documents = []
    for pdf_path in sorted(raw_dir.glob("*.pdf")):
        meta = metadata_map.get(pdf_path.name, {"assureur": "inconnu", "type_contrat": "inconnu"})
        doc = extract_pdf(pdf_path, meta["assureur"], meta["type_contrat"])
        documents.append(doc)
        print(f"  Extrait: {pdf_path.name} — {doc.num_pages} pages, {len(doc.text)} chars")
    return documents


def save_documents(documents: list[ExtractedDocument], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")
    print(f"Sauvegardé {len(documents)} documents dans {output_path}")


def load_documents(input_path: Path) -> list[ExtractedDocument]:
    documents = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            documents.append(ExtractedDocument(**data))
    return documents
