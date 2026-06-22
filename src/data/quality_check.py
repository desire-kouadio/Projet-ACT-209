from collections import Counter

from src.data.pdf_extractor import ExtractedDocument


def check_quality(documents: list[ExtractedDocument]) -> dict:
    stats = {
        "num_documents": len(documents),
        "total_pages": sum(d.num_pages for d in documents),
        "total_chars": sum(len(d.text) for d in documents),
        "avg_chars_per_doc": sum(len(d.text) for d in documents) / max(len(documents), 1),
        "types_contrat": dict(Counter(d.type_contrat for d in documents)),
        "assureurs": dict(Counter(d.assureur for d in documents)),
        "documents_details": [],
        "warnings": [],
    }

    for doc in documents:
        detail = {
            "id": doc.id,
            "assureur": doc.assureur,
            "type_contrat": doc.type_contrat,
            "num_pages": doc.num_pages,
            "num_chars": len(doc.text),
            "chars_per_page": len(doc.text) / max(doc.num_pages, 1),
        }
        stats["documents_details"].append(detail)

        if len(doc.text) < 500:
            stats["warnings"].append(f"{doc.id}: texte très court ({len(doc.text)} chars) — extraction potentiellement échouée")
        if detail["chars_per_page"] < 100:
            stats["warnings"].append(f"{doc.id}: faible densité ({detail['chars_per_page']:.0f} chars/page) — vérifier l'extraction")

    return stats


def print_quality_report(stats: dict) -> None:
    print("=" * 60)
    print("RAPPORT QUALITÉ DES DONNÉES")
    print("=" * 60)
    print(f"Documents: {stats['num_documents']}")
    print(f"Pages totales: {stats['total_pages']}")
    print(f"Caractères totaux: {stats['total_chars']:,}")
    print(f"Moyenne chars/doc: {stats['avg_chars_per_doc']:,.0f}")
    print(f"\nTypes de contrat: {stats['types_contrat']}")
    print(f"Assureurs: {stats['assureurs']}")

    print("\nDétails par document:")
    for d in stats["documents_details"]:
        print(f"  {d['id']:30s} | {d['type_contrat']:6s} | {d['num_pages']:3d} pages | {d['num_chars']:6,} chars")

    if stats["warnings"]:
        print(f"\n⚠ Alertes ({len(stats['warnings'])}):")
        for w in stats["warnings"]:
            print(f"  - {w}")
    else:
        print("\nAucune alerte.")
