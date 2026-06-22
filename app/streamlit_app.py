import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.config import settings
from src.embeddings.embedding_manager import EmbeddingManager
from src.vectorstore.chroma_store import ChromaStore
from src.retrieval.retriever import Retriever
from src.generation.rag_chain import RAGChain
from app.components.sidebar import render_sidebar
from app.components.chat_interface import render_chat
from app.components.metrics_dashboard import render_dashboard

st.set_page_config(
    page_title="AssurBot — Chatbot Assurance RAG",
    page_icon="🛡️",
    layout="wide",
)

st.title("AssurBot — Votre assistant contrats d'assurance")
st.caption("Chatbot RAG basé sur les conditions générales d'assurance (MRH, Auto, Santé)")


@st.cache_resource
def init_rag_chain():
    embedding_manager = EmbeddingManager(model_name=settings.DEFAULT_EMBEDDING_MODEL)
    store = ChromaStore(persist_dir=settings.CHROMA_DB_PATH)
    retriever = Retriever(store=store, embedding_manager=embedding_manager)
    return RAGChain(retriever=retriever)


config = render_sidebar()

tab_chat, tab_dashboard = st.tabs(["Chat", "Dashboard"])

with tab_chat:
    rag_chain = init_rag_chain()
    try:
        doc_count = rag_chain.retriever.store.count()
    except Exception:
        doc_count = 0
    if doc_count == 0:
        st.warning(
            "Aucun document indexé. Lancez d'abord le script d'indexation :\n\n"
            "```bash\npython scripts/index_documents.py\n```"
        )
    else:
        st.success(f"{doc_count} chunks indexés et prêts.")
        st.info(
            "📌 **Les réponses sont basées uniquement sur les documents indexés** "
            "(conditions générales MAAF, MACSF, Harmonie, Aréas, MACIF, MAIF, AXA). "
            "Posez des questions en lien avec ces contrats d'assurance (MRH, Auto, Santé). "
            "Toute question hors de ce cadre donnera lieu à une réponse indiquant que l'information "
            "n'est pas disponible dans les sources."
        )
        render_chat(rag_chain, config)

with tab_dashboard:
    render_dashboard()
