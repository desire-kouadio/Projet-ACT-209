import json
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def render_dashboard() -> None:
    st.header("Dashboard d'évaluation")

    results_path = Path("data/evaluation/eval_results.csv")
    if not results_path.exists():
        st.info("Aucun résultat d'évaluation disponible. Lancez l'évaluation d'abord.")
        return

    df = pd.read_csv(results_path)

    tab1, tab2, tab3 = st.tabs(["Comparaison modèles", "Sensibilité", "Détails"])

    with tab1:
        _render_model_comparison(df)

    with tab2:
        _render_sensitivity(df)

    with tab3:
        _render_details(df)


def _render_model_comparison(df: pd.DataFrame) -> None:
    criteria = ["faithfulness", "relevancy", "completeness", "insurance_accuracy"]
    available = [c for c in criteria if c in df.columns]
    if not available:
        st.warning("Pas de scores du juge disponibles.")
        return

    avg_scores = df.groupby("model")[available].mean()

    fig = go.Figure()
    for model in avg_scores.index:
        values = avg_scores.loc[model].tolist()
        values.append(values[0])
        cats = [c.replace("_", " ").title() for c in available]
        cats.append(cats[0])
        fig.add_trace(go.Scatterpolar(r=values, theta=cats, fill="toself", name=model))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 5])),
        title="Comparaison des modèles — Scores du juge LLM",
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        if "latency_ms" in df.columns:
            fig_lat = px.box(df, x="model", y="latency_ms", title="Distribution des latences (ms)")
            st.plotly_chart(fig_lat, use_container_width=True)
    with col2:
        if "tokens_input" in df.columns and "tokens_output" in df.columns:
            df["tokens_total"] = df["tokens_input"] + df["tokens_output"]
            fig_tok = px.box(df, x="model", y="tokens_total", title="Tokens utilisés par requête")
            st.plotly_chart(fig_tok, use_container_width=True)


def _render_sensitivity(df: pd.DataFrame) -> None:
    if "contract_type" in df.columns and "faithfulness" in df.columns:
        fig = px.box(
            df, x="contract_type", y="faithfulness", color="model",
            title="Faithfulness par type de contrat et modèle",
        )
        st.plotly_chart(fig, use_container_width=True)

    if "difficulty" in df.columns and "relevancy" in df.columns:
        fig = px.box(
            df, x="difficulty", y="relevancy", color="model",
            title="Relevancy par niveau de difficulté",
        )
        st.plotly_chart(fig, use_container_width=True)


def _render_details(df: pd.DataFrame) -> None:
    st.dataframe(
        df[["question", "model", "faithfulness", "relevancy", "completeness",
            "insurance_accuracy", "latency_ms"]].round(2)
        if all(c in df.columns for c in ["faithfulness", "relevancy"])
        else df,
        use_container_width=True,
    )
