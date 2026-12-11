"""API de scoring crédit (FastAPI).

Expose un endpoint ``/predict`` : on envoie les caractéristiques d'un dossier, on reçoit
la probabilité de défaut calibrée, la décision au seuil retenu, et les facteurs
explicatifs SHAP du dossier (pour justifier la décision).

Seules les variables clés sont demandées ; les ~120 variables du modèle sont complétées
par des valeurs par défaut issues du train. Les champs non fournis (``None``) sont ignorés.

Lancement :
    uvicorn api.main:app --reload
    # puis http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.models.scoring import score_applicant

app = FastAPI(
    title="Moteur de scoring crédit",
    description="Estimation de la probabilité de défaut (PD) calibrée + explication SHAP.",
    version="1.0.0",
)


class ScoringRequest(BaseModel):
    """Caractéristiques d'un dossier (toutes optionnelles ; défauts sinon).

    Conformité fair lending : les variables protégées (genre, statut familial,
    nombre d'enfants) sont volontairement absentes - le modèle ne les utilise pas.
    """

    # Scores de solvabilité externes (bureaux de crédit), normalisés 0-1 (1 = très
    # solvable) - les variables les plus prédictives.
    EXT_SOURCE_1: float | None = Field(
        None, ge=0, le=1, examples=[0.5], description="Score solvabilité externe 1 (0-1)"
    )
    EXT_SOURCE_2: float | None = Field(
        None, ge=0, le=1, examples=[0.6], description="Score solvabilité externe 2 (0-1)"
    )
    EXT_SOURCE_3: float | None = Field(
        None, ge=0, le=1, examples=[0.4], description="Score solvabilité externe 3 (0-1)"
    )
    # Montants
    AMT_INCOME_TOTAL: float | None = Field(None, gt=0, examples=[150000])
    AMT_CREDIT: float | None = Field(None, gt=0, examples=[500000])
    AMT_ANNUITY: float | None = Field(None, gt=0, examples=[25000])
    AMT_GOODS_PRICE: float | None = Field(None, gt=0, examples=[450000])
    # Champs conviviaux (convertis vers les variables du modèle)
    AGE_YEARS: float | None = Field(None, ge=18, le=100, examples=[35])
    YEARS_EMPLOYED: float | None = Field(None, ge=0, le=60, examples=[5])
    # Catégorielles non protégées
    NAME_CONTRACT_TYPE: str | None = Field(None, examples=["Cash loans"])
    NAME_EDUCATION_TYPE: str | None = Field(None, examples=["Higher education"])
    NAME_INCOME_TYPE: str | None = Field(None, examples=["Working"])

    def to_model_features(self) -> dict:
        """Mappe les champs vers les colonnes brutes du modèle."""
        data = self.model_dump(exclude_none=True)
        features = {k: v for k, v in data.items() if k not in {"AGE_YEARS", "YEARS_EMPLOYED"}}
        # Conversions années -> jours (convention Home Credit : valeurs négatives)
        if self.AGE_YEARS is not None:
            features["DAYS_BIRTH"] = -self.AGE_YEARS * 365.25
        if self.YEARS_EMPLOYED is not None:
            features["DAYS_EMPLOYED"] = -self.YEARS_EMPLOYED * 365.25
        return features


class Factor(BaseModel):
    variable: str
    contribution: float
    sens: str


class ScoringResponse(BaseModel):
    probability_default: float = Field(..., description="PD calibrée (0-1)")
    decision: str = Field(..., description="'accordé' ou 'refusé' selon le seuil")
    threshold: float
    top_factors: list[Factor]


@app.get("/health")
def health() -> dict:
    """Vérifie que l'API est en ligne."""
    return {"status": "ok"}


@app.post("/predict", response_model=ScoringResponse)
def predict(request: ScoringRequest) -> ScoringResponse:
    """Score un dossier et renvoie PD calibrée, décision et facteurs explicatifs."""
    result = score_applicant(request.to_model_features())
    return ScoringResponse(**result)
