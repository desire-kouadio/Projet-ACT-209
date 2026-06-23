# Projet ACT 209

Système de recherche et de génération augmentée par récupération (RAG) avec interface Streamlit, conçu pour l'analyse et l'interrogation de documents PDF plus precisement de contrats d'assurance.

## Fonctionnalités

- Ingestion et traitement de documents PDF
- Vectorisation et stockage via ChromaDB
- Génération de réponses augmentée (RAG) avec les LLMs Anthropic / OpenAI
- Interface web interactive avec Streamlit
- Évaluation des réponses générées

## Structure du projet

```
.
├── app/                  # Interface Streamlit
│   ├── streamlit_app.py  # Point d'entrée de l'application
│   └── components/       # Composants UI
├── src/                  # Code source principal
│   ├── config.py         # Configuration et variables d'environnement
│   ├── data/             # Chargement et prétraitement des données
│   ├── embeddings/       # Modèles d'embedding
│   ├── vectorstore/      # Gestion de ChromaDB
│   ├── retrieval/        # Logique de récupération
│   ├── generation/       # Génération de réponses (LLM)
│   └── evaluation/       # Évaluation des réponses
├── notebooks/            # Notebooks d'exploration et d'expérimentation
├── scripts/              # Scripts utilitaires
├── data/                 # Données brutes et traitées
├── docs/                 # Documentation
├── tests/                # Tests unitaires et d'intégration
└── requirements.txt      # Dépendances Python
```

## Installation

```bash
# Cloner le dépôt
git clone <url-du-repo>
cd Projet_ACT_209

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Windows : venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt
```

## Configuration

Créer un fichier `.env` à la racine du projet :

```env
ANTHROPIC_API_KEY=your_anthropic_api_key
OPENAI_API_KEY=your_openai_api_key
```

## Lancement

```bash
python3 scripts/index_documents.py # indexe les PDFs
streamlit run app/streamlit_app.py # lancer la démo
python3 scripts/run_evaluation.py # évaluer les modèles.
```

## Technologies

- **LLMs** : Anthropic Claude, OpenAI GPT
- **Vectorstore** : ChromaDB
- **PDF** : pdfplumber, PyPDF2
- **Interface** : Streamlit
- **Embeddings** : tiktoken, scikit-learn
- **Orchestration** : LangChain Text Splitters
