# Model Card : moteur de scoring crédit (probabilité de défaut)

Fiche descriptive du modèle, dans l'esprit des *Model Cards* (Mitchell et al., 2019) et de la
documentation attendue en gouvernance des modèles (cadre type *SR 11-7*, lignes directrices EBA).
Elle décrit le modèle déployé (API et démo).

## 1. Détails du modèle

| Champ | Valeur |
|---|---|
| Nom | Moteur de scoring crédit (PD) |
| Version | 1.0 |
| Type | Classification binaire (défaut vs non-défaut), gradient boosting LightGBM calibré |
| Sortie | Probabilité de défaut (PD) calibrée dans [0, 1], décision (accordé / refusé), facteurs SHAP |
| Cadre | Python 3.12, scikit-learn, LightGBM, SHAP (versions figées, voir `requirements.txt`) |
| Dépôt | Code, tests, API, démo et notebooks associés |

Un modèle enrichi (feature engineering multi-tables, AUC 0.79) existe comme benchmark hors ligne.
Le modèle déployé est volontairement le modèle « table de demande seule » (voir section 2) et
conforme (voir section 8).

## 2. Usage prévu

- Usage principal : estimer la probabilité de défaut d'un nouveau dossier de crédit à la
  consommation, pour appuyer une décision d'octroi, avec une explication par dossier.
- Utilisateurs visés : analystes et chargés de crédit, équipes risque (démonstration pédagogique).
- Choix de la table de demande seule : au moment d'une nouvelle demande, on ne dispose pas toujours
  de tout l'historique comportemental agrégé ; le modèle déployé n'utilise que des informations
  disponibles à la décision.

Hors périmètre (ne pas utiliser pour) :

- toute décision automatique sans revue humaine ;
- un usage en production réelle (ce modèle est un projet de démonstration, non validé) ;
- des populations ou produits différents de ceux du jeu de données (voir section 3) ;
- la tarification ou toute décision fondée sur des caractéristiques protégées (voir section 8).

## 3. Données

- Source : Home Credit Default Risk (Kaggle), crédit à la consommation.
- Volume : 307 511 dossiers ; taux de défaut de 8,1 % (fort déséquilibre, environ 11:1).
- Table : `application` (caractéristiques connues à la demande). Anomalie connue
  `DAYS_EMPLOYED = 365243` neutralisée.
- Découpage : train / validation / test (60/20/20, stratifié sur la cible, graine fixe).
- Limite de représentativité : données d'un prêteur et d'une période donnés, non généralisables
  tel quel à d'autres marchés ou populations.

## 4. Méthodologie

- Anti-fuite : séparation des jeux avant tout préprocessing ; imputation (médiane),
  standardisation et one-hot ajustés sur le train uniquement.
- Déséquilibre : `scale_pos_weight` (pas de sur-échantillonnage).
- Calibration : isotonic ajustée sur la validation (`FrozenEstimator`), pour des PD justes.
- Seuil de décision : piloté par le coût métier (un faux négatif coûte bien plus qu'un faux
  positif), et non par le F1.

## 5. Performance (jeu de test)

| Métrique | Valeur |
|---|---|
| AUC-ROC | 0.759 |
| Gini | 0.517 |
| KS | 0.389 |
| AUC-PR | 0.247 |
| Brier (non calibré, puis calibré) | 0.186, puis 0.068 |

Décision au seuil coût métier de 0.090 (ratio FN:FP de 10:1) : taux de défaut parmi les dossiers
acceptés ramené d'environ 8 % à environ 4 %, coût total réduit d'environ 34 % par rapport à un
seuil naïf.

Ces chiffres sont mesurés sur un découpage interne du jeu d'entraînement, et non sur le jeu de
test de la compétition Kaggle : ils sont indicatifs, et ne correspondent pas à un rang.

## 6. Explicabilité

- Globale : importance SHAP, dominée par les scores de solvabilité externes (`EXT_SOURCE_1/2/3`),
  puis montants, ancienneté d'emploi, âge.
- Individuelle : décomposition SHAP de chaque PD, qui permet de justifier une décision (exigence
  réglementaire pour un refus de crédit).

## 7. Métriques par sous-groupe

Non réalisé. Aucun audit de performance ou d'équité par sous-groupe (par exemple par âge ou région)
n'a été conduit. C'est une limite importante : un modèle peut être globalement performant tout en
étant inéquitable sur un segment. À faire avant tout usage réel.

## 8. Considérations d'équité et éthiques

- Variables protégées exclues du modèle de décision : `CODE_GENDER`, `NAME_FAMILY_STATUS`,
  `CNT_CHILDREN`, `CNT_FAM_MEMBERS`. Motif : le genre est prohibé (UE, arrêt *Test-Achats* ; US,
  *ECOA*) ; statut familial et nombre d'enfants sont des critères protégés ou des proxys du sexe
  (discrimination indirecte).
- Risque résiduel : d'autres variables peuvent rester corrélées à des attributs protégés
  (discrimination indirecte non auditée, voir section 7).
- Explicabilité fournie pour contester ou justifier une décision.

## 9. Limites et mises en garde

- Modèle de démonstration, non validé pour la production.
- Performance spécifique au dataset, sans garantie hors de sa population.
- Pas d'audit d'équité par sous-groupe (section 7).
- Les scores externes `EXT_SOURCE` sont des entrées opaques (anonymisées) : forte dépendance à des
  scores tiers non maîtrisés.
- Hypothèse de coût FN:FP de 10:1 : paramètre métier à calibrer avec les équipes risque.

## 10. Suivi et maintenance recommandés

- Stabilité de population (PSI) : surveiller la dérive des variables d'entrée et du score.
- Suivi de performance : AUC, Gini, KS et re-calibration périodiques (le lien entre score et taux
  de défaut réel se dégrade dans le temps).
- Revue d'équité régulière par sous-groupe.
- Revue humaine systématique des décisions.

## 11. Reproductibilité

- Graines fixées, versions figées (`requirements.txt`), pipeline sérialisé.
- Reconstruire, dans l'ordre : `src.models.baseline`, `lightgbm_model`, `calibration`,
  `business_threshold` (voir README). Tests : `pytest`.

---

*Rédigé à titre pédagogique dans le cadre d'un projet de portfolio. Ne constitue pas un modèle
validé ni un conseil financier.*
