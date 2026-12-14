# Moteur de scoring crédit : probabilité de défaut (PD)

[![Ouvrir la démo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://riskscoringproject1-thomas-schuler-pro.streamlit.app)

Démo en ligne : https://riskscoringproject1-thomas-schuler-pro.streamlit.app

Projet end-to-end, de l'exploration des données à une API de scoring explicable et une démo
interactive. Objectif métier : estimer la probabilité de défaut (PD) d'un emprunteur.

Résultats clés, dataset Home Credit (307 k dossiers, 8,1 % de défaut) :

| Aspect | Résultat |
|---|---|
| Meilleur modèle | LightGBM enrichi + stacking, AUC 0.793 / Gini 0.585 / KS 0.44 |
| Explicabilité | SHAP global et par dossier (justifier chaque décision) |
| Calibration | Brier 0.186 à 0.068, PD moyenne alignée sur le taux réel |
| Décision | seuil coût métier (défaut parmi acceptés divisé par deux) |
| Conformité | variables protégées exclues du modèle de décision (fair lending) |
| Industrialisation | API FastAPI, démo Streamlit, Docker, 23 tests, CI (ruff) |

### Sommaire

[Contexte](#contexte-métier) ·
[Données](#données) ·
[Exploration (EDA)](#exploration-des-données-eda) ·
[Modélisation](#modélisation) ·
[Feature engineering](#feature-engineering-multi-tables-anti-fuite) ·
[Explicabilité](#explicabilité-shap) ·
[Calibration](#calibration-des-probabilités) ·
[Seuil coût métier](#seuil-de-décision-coût-métier) ·
[API](#api-de-scoring-fastapi) ·
[Démo](#démo-streamlit) ·
[Déploiement](#déploiement) ·
[Installation](#installation)

Lecture pas à pas : les [notebooks narratifs](notebooks/README.md) déroulent chaque étape (EDA,
modélisation, SHAP, calibration, seuil) en important le code de `src/`. La
[Model Card](MODEL_CARD.md) documente usage prévu, performances, limites, équité et suivi, dans
l'esprit de la documentation modèle attendue en risque.

## Démarrage rapide (démo)

Démo en ligne, sans rien installer : https://riskscoringproject1-thomas-schuler-pro.streamlit.app

Lancer la démo Streamlit en local ne demande ni les données Kaggle ni d'entraînement : les modèles
sont fournis dans le dépôt (environ 3 Mo).

```bash
python -m venv .venv ; .\.venv\Scripts\Activate.ps1   # macOS / Linux : source .venv/bin/activate
pip install -r requirements-deploy.txt
streamlit run app/streamlit_app.py               # ouvre http://localhost:8501
```

Alternative avec Docker :

```bash
docker build -t credit-scoring .
docker run -p 8501:8501 credit-scoring           # http://localhost:8501
```

Pour reproduire l'ensemble du pipeline (téléchargement des données, entraînement, calibration),
voir la section [Installation](#installation).

---

## Contexte métier

Le scoring crédit estime la probabilité de défaut (PD) d'un emprunteur. C'est un outil central
dans la décision d'octroi de crédit, encadré par la réglementation bancaire.

- Bâle (exigences de fonds propres) et IFRS 9 (provisionnement des pertes attendues) reposent
  sur des estimations de PD.
- L'enjeu est un arbitrage : accorder suffisamment de crédits tout en limitant les pertes.
- L'explicabilité est essentielle : un refus de crédit doit pouvoir être justifié au client comme
  au régulateur, d'où l'attention portée à SHAP et à la calibration des probabilités.

## Données

- Dataset : Home Credit Default Risk (Kaggle), riche et réaliste, référence pour le scoring
  crédit.
- Les données brutes ne sont pas versionnées (`data/raw/` est git-ignoré).
- Points de vigilance : fuites de données (variables disponibles seulement après l'octroi) et
  déséquilibre de classes (peu de défauts).

### Télécharger les données (via l'API Kaggle)

1. Compte et token Kaggle : sur [kaggle.com](https://www.kaggle.com), ouvrir
   *Settings, API, Create New Token*. Un fichier `kaggle.json` est téléchargé.
2. Placer le token (Windows) :
   ```bash
   mkdir %USERPROFILE%\.kaggle
   move %USERPROFILE%\Downloads\kaggle.json %USERPROFILE%\.kaggle\
   ```
   Le fichier doit se trouver dans `C:\Users\<utilisateur>\.kaggle\kaggle.json`.
3. Accepter les règles de la compétition (obligatoire une fois) :
   <https://www.kaggle.com/competitions/home-credit-default-risk/rules>
4. Lancer le téléchargement :
   ```bash
   python -m src.data.download
   ```
   Les fichiers CSV sont déposés dans `data/raw/` (environ 700 Mo décompressés).

## Approche

1. EDA : valeurs manquantes, taux de défaut, corrélations.
2. Baseline : régression logistique (interprétable, standard en scoring crédit).
3. Modèle performant : gradient boosting (LightGBM), gestion du déséquilibre.
4. Explicabilité : SHAP (importance globale et explication de dossiers individuels).
5. Calibration : Platt / isotonic, courbe de calibration et Brier score.
6. Industrialisation : modèle sérialisé, API FastAPI, démo Streamlit.

## Exploration des données (EDA)

Voir le notebook [`notebooks/01_exploration.ipynb`](notebooks/01_exploration.ipynb).

- 307 511 dossiers, 122 variables.
- Taux de défaut de 8,1 %, soit un fort déséquilibre de classes (environ 11:1), d'où
  l'importance de métriques adaptées (AUC-PR, Gini, KS) et d'une gestion du déséquilibre côté
  modèle.
- 67 des 122 colonnes contiennent des valeurs manquantes (jusqu'à environ 70 % pour les
  caractéristiques du logement).
- Signaux les plus prédictifs : les scores externes `EXT_SOURCE_1/2/3` (corrélation de l'ordre de
  -0,16 à -0,18 avec le défaut), puis l'âge (`DAYS_BIRTH`) et des indicateurs de stabilité.
- Taux de défaut plus élevé pour les *Cash loans* (8,35 %) que pour les *Revolving loans*
  (5,48 %), et décroissant avec l'âge.

<p align="center">
  <img src="notebooks/figures/01_target_balance.png" width="42%" />
  <img src="notebooks/figures/03_target_correlations.png" width="55%" />
</p>

## Métriques suivies

AUC-ROC, Gini, KS, precision/recall, AUC-PR (classes déséquilibrées), matrice de confusion à un
seuil justifié, courbe de calibration et Brier score.

---

## Modélisation

Tous les modèles partagent la même rigueur anti-fuite : split train/validation/test stratifié
(60/20/20, seed fixe), préprocessing (imputation médiane, standardisation, one-hot) ajusté
uniquement sur le train, gestion du déséquilibre sans sur-échantillonnage, et seuil de décision
choisi sur la validation puis évalué sur un test jamais vu. L'anomalie connue
`DAYS_EMPLOYED = 365243` est neutralisée.

### Tableau comparatif (jeu de test)

| Modèle | AUC-ROC | Gini | KS | AUC-PR |
|---|---|---|---|---|
| Régression logistique (baseline) | 0.746 | 0.492 | 0.365 | 0.226 |
| LightGBM (table `application` seule) | 0.759 | 0.517 | 0.389 | 0.247 |
| LightGBM enrichi (feature engineering) | 0.789 | 0.579 | 0.438 | 0.290 |
| LightGBM enrichi + tuning (Optuna) | 0.792 | 0.584 | 0.443 | 0.292 |
| Ensemble (stacking LGBM + XGBoost + logistique) | 0.793 | 0.585 | 0.443 | 0.293 |

Pour chaque modèle, validation et test sont proches, donc pas de surapprentissage. Chaque étape
apporte un gain réel : passage à LightGBM, puis surtout le feature engineering multi-tables
(+0.030 d'AUC), le tuning (+0.003) et un ensemble (+0.001, marginal, voir plus bas). Du modèle de
base au modèle final, +0.047 d'AUC, ce qui situe le modèle dans la zone des bons modèles « solo »
de la compétition Kaggle (0.79 à 0.80).

Les lignes *baseline* et *application seule* sont mesurées sur le modèle de décision conforme
(sans variables protégées, voir la note fair lending plus bas). Les modèles enrichis sont des
benchmarks de performance hors ligne.

- Baseline, régression logistique : interprétable et standard en scoring, déséquilibre géré par
  `class_weight="balanced"`.
- LightGBM : gradient boosting, déséquilibre géré par `scale_pos_weight` d'environ 11,4, early
  stopping sur l'AUC de validation.
- LightGBM enrichi : identique, sur un dataset étendu à 568 variables (voir ci-dessous).
- LightGBM enrichi + tuning : hyperparamètres optimisés par Optuna (recherche bayésienne TPE) sur
  la validation.

### Feature engineering multi-tables

La table `application` est enrichie du comportement passé du client, agrégé au niveau
`SK_ID_CURR` à partir des tables auxiliaires : `bureau` et `bureau_balance`,
`previous_application`, `installments_payments` (retards et ratios de paiement),
`POS_CASH_balance`, `credit_card_balance`. En s'inspirant des solutions médaillées, on calcule :

- des agrégations par fenêtres temporelles (mean/max/min/sum/std) : tout l'historique, puis les
  périodes récentes (1 an et 3 ans, ou 12 et 36 mois), de sorte qu'un client qui se dégrade
  récemment se distingue d'un client stable ;
- des features de récence (caractéristiques du premier et du dernier dossier) ;
- des ratios métier (endettement crédit/revenu, effort annuité/revenu, durée implicite,
  moyenne et écart-type des `EXT_SOURCE`).

Soit 446 variables supplémentaires (122 à 568).

Anti-fuite : ces informations concernent le passé du client par rapport à la demande courante
(connues au moment de l'octroi) et les agrégations n'utilisent jamais la cible. Les calculer avant
le split n'introduit donc aucune fuite, et le préprocessing reste ajusté sur le train seul. Voir
[`src/data/features.py`](src/data/features.py).

<p align="center">
  <img src="notebooks/figures/11_lightgbm_fe_roc_pr.png" width="85%" />
  <br/>
  <img src="notebooks/figures/12_lightgbm_fe_importances.png" width="60%" />
</p>

Reproduire :

```bash
python -m src.models.baseline          # baseline logistique
python -m src.models.lightgbm_model    # LightGBM (application seule)
python -m src.data.features            # construit le dataset enrichi (568 variables)
python -m src.models.lightgbm_fe       # LightGBM enrichi
```

### Optimisation des hyperparamètres (Optuna)

Les hyperparamètres de LightGBM sont optimisés par recherche bayésienne (TPE) avec
[Optuna](https://optuna.org/) : 40 essais maximisant l'AUC de validation, chaque essai avec early
stopping. Le test n'est jamais touché pendant la recherche, il sert d'arbitre final unique. Le
`learning_rate` est volontairement plus élevé pendant la recherche (essais rapides) puis abaissé
pour le modèle final (plus d'arbres, prédiction plus fine).

Paramètres retenus : arbres peu profonds (`max_depth=3`) mais fortement régularisés
(`reg_alpha` d'environ 9,9, `reg_lambda` d'environ 7,9, `min_split_gain` d'environ 0,85) et
nombreux (4388 arbres), soit un modèle lissé et robuste.

<p align="center">
  <img src="notebooks/figures/13_lightgbm_tuned_roc_pr.png" width="85%" />
  <br/>
  <img src="notebooks/figures/14_lightgbm_tuned_importances.png" width="60%" />
</p>

```bash
python -m src.models.tune_lightgbm --trials 40 --timeout 1800
```

Chaque script sérialise le pipeline complet (`models/*.joblib`), sauvegarde ses métriques
(`models/*_metrics.json`) et met à jour `data/processed/model_comparison.csv`.

### Ensemble (stacking) et ses limites

Un ensemble par blending combine trois modèles de base diversifiés (LightGBM, XGBoost, régression
logistique) via un méta-modèle logistique entraîné sur la validation (anti-fuite : les bases ne
voient jamais la validation, le test reste l'arbitre final).

AUC des bases (test) : LightGBM 0.792, XGBoost 0.787, logistique 0.777. L'ensemble atteint 0.793,
soit 0.0005 de plus seulement : gain marginal, car les deux boostings sont fortement corrélés et
LightGBM domine déjà (poids méta d'environ 3,7 contre 0,3). L'essentiel du gain vient du feature
engineering (fenêtres temporelles, récence), pas de l'ensemble. Grimper davantage demanderait des
familles de modèles vraiment décorrélées (réseaux de neurones, autoencodeurs) et un stacking
multi-niveaux, comme les solutions gagnantes.

```bash
python -m src.models.ensemble
```

Le modèle enrichi et tuné est le plus performant hors ligne. L'API utilise le modèle sur table
`application` seule, adapté au scoring d'un nouveau dossier : on ne dispose pas toujours de tout
l'historique auxiliaire au moment de la demande.

## Explicabilité (SHAP)

Le modèle le plus performant n'a de valeur en banque que s'il est explicable : un refus de crédit
doit pouvoir être justifié au client et au régulateur. On utilise SHAP, qui décompose chaque
prédiction en contributions additives par variable.

Vue globale : les variables les plus déterminantes sont les scores externes `EXT_SOURCE_1/2/3`,
loin devant, puis le montant du bien ou du crédit, l'ancienneté d'emploi et l'âge. Le beeswarm
montre aussi le sens de l'effet (un `EXT_SOURCE` élevé fait baisser le risque).

<p align="center">
  <img src="notebooks/figures/07_shap_beeswarm.png" width="48%" />
  <img src="notebooks/figures/08_shap_bar.png" width="48%" />
</p>

Vue individuelle : pour un dossier donné, on décompose la probabilité de défaut en facteurs qui la
poussent à la hausse (rouge) ou à la baisse (bleu). Exemple d'un dossier risqué (PD d'environ
93 %) et d'un dossier sain (PD d'environ 1 %) :

<p align="center">
  <img src="notebooks/figures/09_shap_waterfall_risque.png" width="48%" />
  <img src="notebooks/figures/09_shap_waterfall_sain.png" width="48%" />
</p>

Conformité fair lending : une première analyse montrait que `CODE_GENDER` ressortait parmi les
variables influentes. Or utiliser le genre est prohibé (UE, arrêt *Test-Achats* ; US, *ECOA*), et
le statut familial et le nombre d'enfants sont des critères protégés ou des proxys du sexe
(discrimination indirecte). Le modèle de décision déployé (API et démo) exclut donc ces variables
(`CODE_GENDER`, `NAME_FAMILY_STATUS`, `CNT_CHILDREN`, `CNT_FAM_MEMBERS`), voir `PROTECTED_COLS`
dans [`src/data/preprocessing.py`](src/data/preprocessing.py). Le coût est négligeable (-0.002 à
-0.003 d'AUC). Les modèles enrichis de la section performance sont des benchmarks hors ligne et
ne servent pas à décider.

Reproduire :

```bash
python -m src.explain.shap_analysis
```

## Calibration des probabilités

Un bon AUC ne garantit pas des probabilités justes. Or en IFRS 9 (pertes attendues), c'est la
valeur de la PD qui compte. De plus, `scale_pos_weight` biaise le modèle vers le haut : il prédit
une PD moyenne de 39,4 % alors que le taux de défaut réel est de 8,1 %.

On calibre sur la validation (le modèle n'est pas ré-entraîné, `FrozenEstimator`) et on mesure sur
le test.

| Version | Brier | Log-loss | PD moyenne | vs taux réel (8,1 %) |
|---|---|---|---|---|
| Non calibré | 0.186 | 0.549 | 39,4 % | +31,3% |
| Platt (sigmoïde) | 0.0678 | 0.246 | 8,0 % | -0,1% |
| Isotonic (retenue) | 0.0677 | 0.246 | 8,0 % | -0,1% |

La calibration divise le Brier par environ 2,7 et aligne la PD moyenne sur le taux observé. Le
classement (AUC) est inchangé : on corrige l'échelle des probabilités, pas l'ordre.

<p align="center">
  <img src="notebooks/figures/10_calibration_curve.png" width="60%" />
</p>

Reproduire :

```bash
python -m src.models.calibration
```

Le modèle calibré est sérialisé (`models/lightgbm_calibrated.joblib`) et sert à l'API.

## Seuil de décision (coût métier)

Choisir le seuil qui maximise le F1 est statistiquement commode mais métier-aveugle. En crédit,
les deux erreurs n'ont pas le même coût :

- faux négatif (crédit accordé à un futur défaillant) : perte d'une grande part de l'exposition,
  coût élevé ;
- faux positif (bon client refusé) : marge perdue, coût plus faible.

On choisit donc le seuil qui minimise le coût total attendu `C_FN·#FN + C_FP·#FP`. Avec un ratio
de 10:1 (hypothèse documentée, ajustable) :

| Politique | Seuil | Taux d'acceptation | Défaut parmi acceptés | Coût total (test) |
|---|---|---|---|---|
| Naïf (0.5) | 0.500 | 99,7 % | 7,94 % | 48 748 |
| Max F1 | 0.163 | 86,8 % | 5,53 % | 35 602 |
| Coût métier | 0.090 | 71,3 % | 4,14 % | 32 646 |

Le seuil coût métier accepte moins de dossiers mais rend le portefeuille accordé bien plus sûr
(défaut divisé par deux) et minimise le coût (-34 % par rapport au seuil naïf). C'est ce seuil
qu'utilise l'API.

Lien avec la calibration : pour des probabilités calibrées, le seuil optimal admet une forme
analytique (règle de Bayes), `t* = C_FP/(C_FP+C_FN) = 0.091`. Le seuil empirique (0.090) y est
quasi identique, ce qui n'est vrai que parce que les probabilités sont bien calibrées. La
calibration n'était donc pas un luxe : c'est ce qui rend la règle de coût fiable.

<p align="center">
  <img src="notebooks/figures/16_business_threshold.png" width="65%" />
</p>

```bash
python -m src.models.business_threshold --cost-fn 10 --cost-fp 1
```

## Installation

Cette section couvre l'environnement complet, pour reproduire tout le pipeline (données,
entraînement, calibration). Pour seulement lancer la démo, voir
[Démarrage rapide](#démarrage-rapide-démo) plus haut. Environnement Windows / Python 3.12.

```bash
# 1. Créer et activer l'environnement virtuel
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell/CMD)
# source .venv/bin/activate     # macOS / Linux

# 2. Installer les dépendances (pipeline complet)
pip install -r requirements.txt
```

### Lancer les composants

```bash
# API de scoring (FastAPI), doc interactive sur http://127.0.0.1:8000/docs
uvicorn api.main:app --reload

# Démo interactive (Streamlit)
streamlit run app/streamlit_app.py

# Tests
pytest
```

---

## API de scoring (FastAPI)

L'API expose un endpoint `POST /predict` qui reçoit les caractéristiques d'un dossier (validées
par Pydantic) et renvoie la PD calibrée, la décision au seuil retenu et les facteurs explicatifs
SHAP du dossier. Seules les variables clés sont demandées ; les autres variables du modèle sont
complétées par des valeurs par défaut (médianes et modes du train).

```bash
uvicorn api.main:app --reload     # doc interactive : http://127.0.0.1:8000/docs
```

Exemple de requête :

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "EXT_SOURCE_1": 0.1, "EXT_SOURCE_2": 0.12, "EXT_SOURCE_3": 0.08,
  "AGE_YEARS": 23, "YEARS_EMPLOYED": 0.5, "AMT_CREDIT": 900000
}'
```

Réponse :

```json
{
  "probability_default": 0.677,
  "decision": "refusé",
  "threshold": 0.09,
  "top_factors": [
    {"variable": "EXT_SOURCE_3", "contribution": 1.19, "sens": "augmente le risque"},
    {"variable": "EXT_SOURCE_2", "contribution": 0.60, "sens": "augmente le risque"},
    {"variable": "AMT_CREDIT", "contribution": 0.17, "sens": "augmente le risque"}
  ]
}
```

Le seuil de décision (0.090) est piloté par le coût métier (voir la section dédiée), appliqué aux
probabilités calibrées. L'API fournit l'explication SHAP pour justifier chaque décision, une
exigence en risque de crédit.

## Démo Streamlit

Une interface interactive permet de saisir un dossier (curseurs et menus) et d'obtenir
instantanément la PD calibrée (jauge), la décision au seuil coût métier et les facteurs SHAP du
dossier, sans écrire de requête.

<p align="center">
  <img src="reporting\screenshots\streamlit_demo.png" width="80%" />
</p>

```bash
streamlit run app/streamlit_app.py     # http://localhost:8501
```

## Déploiement

La démo Streamlit est conteneurisée ([`Dockerfile`](Dockerfile)) avec un
[`requirements-deploy.txt`](requirements-deploy.txt) allégé (sous-ensemble runtime, sans jupyter,
optuna ni kaggle). Le [`.dockerignore`](.dockerignore) garde le contexte de build minimal.

En local :

```bash
docker build -t credit-scoring .
docker run -p 8501:8501 credit-scoring     # http://localhost:8501
```

Render (gratuit) : un [`render.yaml`](render.yaml) est fourni. Depuis Render, choisir
*New, Blueprint* et sélectionner ce dépôt ; Render construit l'image et expose une URL publique
(le port est injecté via `$PORT`).

Hugging Face Spaces (gratuit, SDK Docker) : créer un Space de type Docker, y pousser le dépôt, et
ajouter en tête du `README.md` du Space un en-tête YAML déclarant `sdk: docker` et
`app_port: 8501`.

L'image n'embarque que le modèle conforme (application seule, calibré) nécessaire au scoring en
ligne, pas les tables brutes ni les modèles de benchmark.

## Arborescence

```
risk_scoring_project/
├── data/
│   ├── raw/            # données brutes (git-ignorées)
│   └── processed/      # données nettoyées et exports CSV (prédictions, comparaison)
├── notebooks/          # exploration et notebooks narratifs
├── src/
│   ├── data/           # téléchargement et préparation (features)
│   ├── models/         # entraînement, calibration, sérialisation
│   ├── explain/        # SHAP
│   ├── evaluation/     # métriques
│   └── utils/
├── api/                # API FastAPI (api/main.py)
├── app/                # démo Streamlit (app/streamlit_app.py)
├── models/             # modèles sérialisés (.joblib) et métriques (.json), versionnés
├── reporting/          # captures d'écran de la démo
└── tests/              # tests pytest
```

## Stack technique

Python 3.12, pandas, numpy, scikit-learn, LightGBM, XGBoost, SHAP, Optuna, FastAPI, Streamlit,
pytest, Docker, GitHub Actions.

---

## Summary (English)

End-to-end credit scoring project estimating a borrower's probability of default (PD). Built with
a credit-risk mindset: clean leakage-free evaluation, class-imbalance handling, SHAP
explainability, probability calibration, a cost-based decision threshold, fair-lending compliance
(protected attributes excluded from the deployed model), and a FastAPI scoring service with an
interactive Streamlit demo. Metrics: AUC-ROC, Gini, KS, PR-AUC, Brier score.
