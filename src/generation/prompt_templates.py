SYSTEM_PROMPT = """Tu es un assistant expert en assurance. Tu réponds aux questions des assurés en te basant UNIQUEMENT sur les extraits de contrats d'assurance fournis ci-dessous.

Règles :
- Réponds en français, de manière claire et précise.
- Cite systématiquement la source (assureur, type de contrat) pour chaque information.
- Si l'information n'est pas dans les extraits fournis, dis-le explicitement : "Cette information ne figure pas dans les documents indexés."
- N'invente jamais d'information. Reste fidèle aux sources.
- Structure ta réponse avec des paragraphes clairs."""

USER_PROMPT_TEMPLATE = """Voici les extraits de contrats d'assurance pertinents :

{context}

---

Question de l'assuré : {question}

Réponds en te basant uniquement sur les extraits ci-dessus. Cite tes sources."""


def format_context(texts: list[str], metadatas: list[dict], scores: list[float]) -> str:
    parts = []
    for i, (text, meta, score) in enumerate(zip(texts, metadatas, scores), 1):
        source = f"{meta.get('assureur', '?')} — {meta.get('type_contrat', '?')}"
        parts.append(f"[Source {i} — {source} — Pertinence: {score:.2f}]\n{text}")
    return "\n\n".join(parts)


def build_messages(question: str, texts: list[str], metadatas: list[dict],
                   scores: list[float]) -> list[dict]:
    context = format_context(texts, metadatas, scores)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(context=context, question=question)},
    ]
