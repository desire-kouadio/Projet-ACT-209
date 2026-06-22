import json

from openai import OpenAI

from src.config import settings


JUDGE_SYSTEM_PROMPT = """Tu es un évaluateur expert en assurance. Tu évalues la qualité des réponses d'un chatbot assuranciel.

Pour chaque réponse, tu attribues une note de 1 à 5 sur 4 critères :

1. **Faithfulness** (Fidélité) : La réponse est-elle fidèle aux sources fournies ? Pas d'hallucination ?
   - 1: Invente des informations absentes des sources
   - 3: Globalement fidèle avec quelques imprécisions
   - 5: Parfaitement fidèle aux sources

2. **Relevancy** (Pertinence) : La réponse répond-elle précisément à la question ?
   - 1: Hors sujet
   - 3: Partiellement pertinente
   - 5: Répond directement et précisément

3. **Completeness** (Complétude) : Tous les aspects de la question sont-ils couverts ?
   - 1: Très incomplet
   - 3: Couvre les points principaux
   - 5: Exhaustif

4. **Insurance_Accuracy** (Précision assurantielle) : Les termes et concepts d'assurance sont-ils corrects ?
   - 1: Erreurs graves sur les concepts
   - 3: Globalement correct
   - 5: Terminologie et concepts parfaitement maîtrisés

Réponds UNIQUEMENT en JSON avec ce format :
{"faithfulness": X, "relevancy": X, "completeness": X, "insurance_accuracy": X, "justification": "..."}"""

JUDGE_USER_TEMPLATE = """Question posée : {question}

Sources fournies au chatbot :
{sources}

Réponse du chatbot :
{answer}

Réponse de référence :
{reference}

Évalue la réponse du chatbot selon les 4 critères. Réponds en JSON."""


def evaluate_with_judge(question: str, answer: str, sources: list[str],
                        reference: str = "") -> dict:
    client = OpenAI(api_key=settings.OPENAI_API_KEY)

    sources_text = "\n---\n".join(sources) if sources else "(aucune source)"

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": JUDGE_USER_TEMPLATE.format(
                question=question,
                sources=sources_text,
                answer=answer,
                reference=reference or "(pas de référence)",
            )},
        ],
        temperature=0.0,
        max_tokens=500,
        response_format={"type": "json_object"},
    )

    try:
        result = json.loads(response.choices[0].message.content)
    except json.JSONDecodeError:
        result = {
            "faithfulness": 0, "relevancy": 0, "completeness": 0,
            "insurance_accuracy": 0, "justification": "Erreur de parsing",
        }

    result["judge_tokens"] = response.usage.prompt_tokens + response.usage.completion_tokens
    return result
