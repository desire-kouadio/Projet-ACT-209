import streamlit as st

from src.generation.rag_chain import RAGChain, RAGResponse


def render_chat(rag_chain: RAGChain, config: dict) -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                _render_sources(msg["sources"], msg.get("metadata", {}))

    prompt = st.chat_input("Posez votre question sur vos contrats d'assurance...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Recherche dans les contrats..."):
                response = rag_chain.query(
                    question=prompt,
                    model=config["model"],
                    top_k=config["top_k"],
                    temperature=config["temperature"],
                    type_contrat=config.get("type_contrat"),
                )
            st.markdown(response.answer)

            metadata = {
                "model": response.model,
                "latency_ms": response.latency_ms,
                "tokens_input": response.tokens_input,
                "tokens_output": response.tokens_output,
            }
            _render_sources(response.sources, metadata)

            st.session_state.messages.append({
                "role": "assistant",
                "content": response.answer,
                "sources": response.sources,
                "metadata": metadata,
            })


def _render_sources(sources: list[dict], metadata: dict) -> None:
    if metadata:
        cols = st.columns(3)
        cols[0].metric("Modèle", metadata.get("model", "?"))
        cols[1].metric("Latence", f"{metadata.get('latency_ms', 0):.0f} ms")
        cols[2].metric("Tokens", f"{metadata.get('tokens_input', 0) + metadata.get('tokens_output', 0)}")

    if sources:
        with st.expander(f"Sources utilisées ({len(sources)})"):
            for i, src in enumerate(sources, 1):
                score = src.get("score", 0)
                assureur = src.get("assureur", "?")
                type_c = src.get("type_contrat", "?")
                st.markdown(f"**Source {i}** — {assureur} ({type_c}) — Score: {score:.3f}")
                st.text(src.get("text", "")[:300] + "...")
                st.markdown("---")
