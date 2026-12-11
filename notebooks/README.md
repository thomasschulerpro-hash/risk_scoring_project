# Notebooks : lecture narrative du projet

Ces notebooks présentent le projet étape par étape. Ils importent le code de `src/` (aucune
logique dupliquée) et affichent les résultats et figures en ligne. Le code de production vit dans
`src/`, `api/` et `app/` (testé, exposé en API, couvert par la CI).

| Numéro | Notebook | Contenu |
|---|---|---|
| 01 | [`01_exploration.ipynb`](01_exploration.ipynb) | EDA : taux de défaut, valeurs manquantes, premières corrélations |
| 02 | [`02_modelisation.ipynb`](02_modelisation.ipynb) | Baseline, LightGBM, feature engineering, tuning, ensemble |
| 03 | [`03_explicabilite_shap.ipynb`](03_explicabilite_shap.ipynb) | SHAP : importance globale et explication de dossiers individuels |
| 04 | [`04_calibration_et_seuil.ipynb`](04_calibration_et_seuil.ipynb) | Calibration des probabilités et seuil de décision coût métier |

Pour relancer un notebook : `jupyter notebook` depuis la racine, ou
`jupyter nbconvert --to notebook --execute --inplace notebooks/<nom>.ipynb`. Les notebooks
utilisent le modèle conforme (variables protégées exclues) et les données téléchargées via
`python -m src.data.download`.
