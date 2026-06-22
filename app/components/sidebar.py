import streamlit as st

from src.generation.llm_factory import AVAILABLE_MODELS


def render_sidebar() -> dict:
    st.sidebar.title("Configuration")

    model = st.sidebar.selectbox(
        "Modèle LLM",
        options=list(AVAILABLE_MODELS.keys()),
        format_func=lambda m: f"{m} — {AVAILABLE_MODELS[m]['description']}",
    )

    top_k = st.sidebar.slider("Nombre de sources (top-k)", min_value=1, max_value=10, value=5)
    temperature = st.sidebar.slider("Température", min_value=0.0, max_value=1.0, value=0.3, step=0.1)

    type_contrat = st.sidebar.selectbox(
        "Filtrer par type de contrat",
        options=["Tous", "mrh", "auto", "sante"],
        format_func=lambda t: {"Tous": "Tous les contrats", "mrh": "Multirisque Habitation",
                                "auto": "Automobile", "sante": "Complémentaire Santé"}.get(t, t),
    )

    if st.sidebar.button("Réinitialiser la conversation"):
        st.session_state.messages = []
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.markdown("### À propos")
    st.sidebar.markdown(
        "**AssurBot** est un chatbot RAG qui répond aux questions "
        "sur les contrats d'assurance en se basant sur les conditions "
        "générales indexées (MRH, Auto, Santé)."
    )

    return {
        "model": model,
        "top_k": top_k,
        "temperature": temperature,
        "type_contrat": type_contrat if type_contrat != "Tous" else None,
    }
