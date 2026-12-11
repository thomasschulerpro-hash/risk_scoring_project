"""Démonstration interactive du moteur de scoring crédit (Streamlit).

À partir des caractéristiques d'un dossier, l'interface renvoie la probabilité de
défaut (PD) calibrée, la décision au seuil coût métier et les facteurs explicatifs SHAP.

Lancement :
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

# Rendre le package `src` importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.scoring import score_applicant  # noqa: E402

st.set_page_config(page_title="Scoring crédit", layout="wide")
st.title("Moteur de scoring crédit")
st.caption(
    "Estimation de la probabilité de défaut (PD) calibrée, décision au seuil coût métier, "
    "et explication SHAP du dossier."
)

# --- Formulaire de saisie ---
with st.sidebar:
    st.header("Caractéristiques du dossier")
    st.subheader("Scores de solvabilité externes")
    st.caption(
        "Scores fournis par des bureaux de crédit, normalisés de 0 (risqué) "
        "à 1 (très solvable). Ce sont les variables les plus prédictives."
    )
    ext1 = st.slider("Score externe 1", 0.0, 1.0, 0.5, 0.01)
    ext2 = st.slider("Score externe 2", 0.0, 1.0, 0.5, 0.01)
    ext3 = st.slider("Score externe 3", 0.0, 1.0, 0.5, 0.01)

    st.subheader("Profil")
    age = st.slider("Âge (ans)", 18, 75, 35)
    years_emp = st.slider("Ancienneté d'emploi (ans)", 0, 50, 5)

    st.subheader("Financier")
    income = st.number_input("Revenu annuel", 10_000, 2_000_000, 150_000, step=5_000)
    credit = st.number_input("Montant du crédit", 10_000, 4_000_000, 500_000, step=10_000)
    annuity = st.number_input("Annuité", 1_000, 300_000, 25_000, step=1_000)
    goods = st.number_input("Prix du bien", 10_000, 4_000_000, 450_000, step=10_000)

    st.subheader("Contrat")
    contract = st.selectbox("Type de contrat", ["Cash loans", "Revolving loans"])
    education = st.selectbox(
        "Niveau d'études",
        [
            "Secondary / secondary special",
            "Higher education",
            "Incomplete higher",
            "Lower secondary",
            "Academic degree",
        ],
    )
    income_type = st.selectbox(
        "Type de revenu",
        [
            "Working",
            "Commercial associate",
            "Pensioner",
            "State servant",
            "Unemployed",
            "Student",
            "Businessman",
        ],
    )

    st.caption(
        "Conformité : genre, statut familial et nombre d'enfants sont "
        "volontairement exclus (non-discrimination)."
    )
    submitted = st.button("Évaluer le dossier", type="primary", use_container_width=True)


def build_features() -> dict:
    """Mappe les champs du formulaire vers les variables du modèle."""
    return {
        "EXT_SOURCE_1": ext1,
        "EXT_SOURCE_2": ext2,
        "EXT_SOURCE_3": ext3,
        "DAYS_BIRTH": -age * 365.25,
        "DAYS_EMPLOYED": -years_emp * 365.25,
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": goods,
        "NAME_CONTRACT_TYPE": contract,
        "NAME_EDUCATION_TYPE": education,
        "NAME_INCOME_TYPE": income_type,
    }


if submitted:
    with st.spinner("Évaluation en cours..."):
        result = score_applicant(build_features(), top_k=8)
    pd_pct = result["probability_default"] * 100
    threshold_pct = result["threshold"] * 100
    refuse = result["decision"] == "refusé"

    col1, col2 = st.columns([1, 1])
    with col1:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=pd_pct,
                number={"suffix": " %"},
                title={"text": "Probabilité de défaut (PD)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#e76f51" if refuse else "#2a9d8f"},
                    "threshold": {"line": {"color": "black", "width": 3}, "value": threshold_pct},
                    "steps": [
                        {"range": [0, threshold_pct], "color": "#e8f5e9"},
                        {"range": [threshold_pct, 100], "color": "#fdecea"},
                    ],
                },
            )
        )
        gauge.update_layout(height=320, margin=dict(t=40, b=10))
        st.plotly_chart(gauge, use_container_width=True)
        if refuse:
            st.error(
                f"Décision : **CRÉDIT REFUSÉ** (PD {pd_pct:.1f} % >= seuil {threshold_pct:.1f} %)"
            )
        else:
            st.success(
                f"Décision : **CRÉDIT ACCORDÉ** (PD {pd_pct:.1f} % < seuil {threshold_pct:.1f} %)"
            )
        st.caption(
            "Seuil **coût métier** (minimise le coût attendu, un défaut non détecté "
            "coûtant bien plus qu'un bon client refusé)."
        )

    with col2:
        st.subheader("Facteurs explicatifs (SHAP)")
        factors = result["top_factors"][::-1]
        fig = go.Figure(
            go.Bar(
                x=[f["contribution"] for f in factors],
                y=[f["variable"] for f in factors],
                orientation="h",
                marker_color=["#e76f51" if f["contribution"] > 0 else "#2a9d8f" for f in factors],
            )
        )
        fig.update_layout(
            height=360,
            margin=dict(t=10, b=10),
            xaxis_title="Contribution au risque (rouge = augmente, vert = diminue)",
        )
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info(
        "Renseigner les caractéristiques dans le panneau de gauche, puis cliquer sur "
        "« Évaluer le dossier »."
    )
