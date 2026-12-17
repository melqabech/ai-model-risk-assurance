# AI Model Risk & Assurance : valider et surveiller un modèle de ML

Projet de portfolio Data Science / Risk Analytics. L'objectif n'est pas seulement d'entraîner un bon modèle, mais de **décider s'il est assez fiable pour être utilisé**, puis de détecter sa dégradation après déploiement. Le cadre suit les axes de la gestion du risque de modèle : solidité conceptuelle, analyse des résultats et suivi continu (Fed SR 11-7), ainsi que les dimensions de confiance du NIST AI RMF (validité, robustesse, explicabilité, équité).

## Cinq questions, cinq modules
| Question | Module | Méthodes |
|---|---|---|
| 1. Le modèle est-il performant ? | `validation.py`, `models.py` | 7 modèles (logistique, L1, L2, Elastic Net, RF, XGBoost, LightGBM + Optuna), AUC / Gini / KS / PR-AUC, IC bootstrap, DeLong, CV 5×2 |
| 2. Ses probabilités sont-elles fiables ? | `validation.py` | diagrammes de fiabilité, Brier, ECE, Hosmer-Lemeshow, Spiegelhalter, pente/intercept de calibration, Platt vs isotonique |
| 3. Est-il robuste ? | `robustness.py` | valeurs manquantes, valeurs extrêmes, bruit, covariate shift, changement de prévalence, tests de monotonie |
| 4. Est-il explicable et équitable ? | `explain.py`, `fairness.py` | SHAP (global, local, stabilité bootstrap), PDP + ICE, TPR / FPR / PPV / ratio d'impact par groupe avec IC |
| 5. Comment détecter sa dégradation ? | `drift.py` | PSI, CSI, KS, Jensen-Shannon, classifieur de domaine, Page-Hinkley, PELT, feux tricolores |

## Choix des jeux de données
| Jeu | Rôle | Pourquoi |
|---|---|---|
| **UCI Default of Credit Card Clients** (30 000 clients) | cas principal | le plus proche du risque de crédit bancaire, déjà maîtrisé dans le projet Credit Scoring |
| **German Credit** (1 000) | portabilité | petit échantillon : montre les limites de la sélection et de la calibration quand les données manquent |
| **Adult** (48 842) | équité | attributs sensibles (sexe, origine) et écarts de taux de base marqués, référence classique en fairness |
| **Bank Marketing** (41 188, mai 2008 → nov. 2010) | dérive **réelle** | le seul jeu ordonné dans le temps : permet une validation hors période sans simulation |

Les attributs sensibles (`SEX`, `race`, `personal_status`) sont **exclus des modèles** et servent uniquement à l'audit. La variable `duration` de Bank Marketing est exclue (connue seulement après l'appel : fuite de cible).

## Protocole
Découpage stratifié 60 / 20 / 20 : **entraînement** (modèles, CV, Optuna), **validation** (choix du modèle, de la calibration et du seuil), **test** (évaluation finale uniquement). Seuil choisi par minimisation d'un coût hypothétique FN : FP = 5 : 1. La règle de sélection est multicritère : meilleure AUC de validation, puis, parmi les modèles non significativement différents (DeLong p > 0,05), le mieux calibré.

## Résultats principaux (UCI, test, n = 6 000)
| Modèle | AUC [IC 95 %] | Brier | ECE | Rappel au seuil |
|---|---|---|---|---|
| Logistique (L1 / L2 / EN ≈ identiques) | 0,750 | 0,142 | 1,6 % | 64,6 % |
| XGBoost | 0,783 | 0,135 | 1,3 % | 73,4 % |
| LightGBM | 0,782 | 0,135 | 1,8 % | 72,5 % |
| **Random Forest + isotonique (champion retenu en validation)** | **0,777 [0,762 ; 0,792]** | 0,136 | 1,9 % | 75,8 % |

**Constats de validation**
- **Performance** : les ensembles d'arbres battent la logistique de +2,8 points d'AUC (DeLong p < 0,001). La régularisation L1 / L2 / EN n'apporte rien ici (C optimal faible pénalisation, AUC CV 0,763 dans tous les cas).
- **Instabilité de la sélection** : le champion choisi sur la validation (RF) est battu sur le test par XGBoost (−0,6 point, p = 0,009). C'est une **constatation de validation** : avec 6 000 observations, l'écart entre les meilleurs modèles est du même ordre que le bruit d'échantillonnage. Recommandation : décider sur la stabilité (CV répétée) et la simplicité, pas sur le dernier millième d'AUC.
- **Calibration** : bonne (ECE 1,9 %, Spiegelhalter p = 0,14, HL p = 0,24 avec l'isotonique). Sous changement de prévalence (taux de défaut 10 % → 50 %), l'AUC ne bouge pas mais l'ECE monte jusqu'à 21 % ; la **correction bayésienne du taux de base** la ramène à 1,6–3,5 %.
- **Robustesse** : 30 % de valeurs manquantes sur 5 variables clés → −0,7 point d'AUC ; bruit de 0,25 σ → −2,4 points (feu orange) ; 1 σ → −7,4 points. La PD est croissante avec le retard (`PAY_1`) chez 83 % des clients et décroissante avec le plafond chez 82 % (solidité conceptuelle acceptable, non garantie : aucune contrainte de monotonie imposée).
- **Explicabilité** : retards récents, historique de retards, plafond et utilisation dominent (SHAP). Les explications sont stables : ρ de Spearman moyen 0,95 entre 5 ré-entraînements bootstrap.
- **Équité** : ratio d'impact minimal 0,84 (clients de plus de 45 ans, dont le taux de défaut réel est plus élevé : 25 % contre 21 %). Les femmes ont un taux de signalement inférieur de 2,7 points (IC [0,3 ; 5,0]) cohérent avec leur taux de défaut plus faible. Pas d'alerte au sens de la règle des 4/5.

**Portabilité du cadre** : sur **Adult**, le ratio d'impact femmes/hommes vaut 0,37 (feu rouge) : il reflète des taux de base très différents (11 % contre 30 %) et la présence de variables proxy (`relationship`), ce qui exige une analyse contextuelle avant toute conclusion. Sur **German Credit** (200 observations de test), la logistique L2 (AUC 0,797) bat le champion LightGBM + isotonique (0,749) : la calibration isotonique sur 200 points dégrade la discrimination. Le cadre le signale ; en production on préférerait la logistique et Platt.

## Simulation de déploiement (24 lots mensuels de 1 500 dossiers)
| Phase | PSI score | PSI max. variable | AUC classifieur de domaine | AUC | ECE |
|---|---|---|---|---|---|
| 1. stable (lots 1-8) | 0,007 | 0,02 | 0,55 | 0,78 | 3 % |
| 2. data drift (9-16) | 0,068 | 0,41 | 0,66 | 0,76 | 3 % |
| 3. concept drift (17-24) | 0,166 | 0,91 | 0,76 | 0,71 | 6 % |

Le **data drift** (clientèle plus jeune, plafonds plus faibles) est détecté par les variables (PSI > 0,25 dès le lot 12) sans dégradation forte de la performance. Le **concept drift** (choc économique : des clients sans retard font défaut) n'est visible qu'avec les étiquettes : Page-Hinkley sur l'écart observé − prédit déclenche aux lots 21 à 24, l'ECE passe au rouge au lot 21, PELT place la rupture d'AUC après le lot 15. **Leçon** : un PSI faible ne garantit pas que le modèle fonctionne ; il faut surveiller à la fois les entrées et la performance différée.

## Dérive réelle : Bank Marketing
Un modèle entraîné sur mai-juillet 2008 discrimine mal **dès le départ** : AUC 0,58 en validation croisée dans sa propre période et 0,53 sur le mois suivant (validation, août 2008). Hors période, son AUC oscille entre 0,39 et 0,61 selon le trimestre. Une validation croisée **aléatoire** sur tout l'historique affiche pourtant 0,80 (0,74 sans variables macro) : en mélangeant les périodes, le modèle apprend surtout à reconnaître l'époque, donc le taux de souscription, qui passe de 5 % à plus de 50 % après la crise de 2008. Le classifieur de domaine distingue chaque trimestre de la référence (AUC 0,66 à 1,0), alors que le PSI du score reste souvent sous 0,10 : la calibration s'effondre (5 % prédit contre 45 à 57 % observé) sans que le PSI ne l'annonce. La recalibration sur le trimestre précédent ramène le Brier d'environ 0,47 à 0,25, c'est-à-dire au niveau d'une prévision constante au taux de base : elle corrige le niveau, pas la discrimination, et elle dégrade le trimestre 2009T2 (0,13 → 0,21), où le taux retombe. Le ré-entraînement sur l'historique cumulé (sans variables macro) remonte l'AUC jusqu'à 0,72. Ce cas réel illustre trois risques : une validation aléatoire qui mélange les périodes est trop optimiste, le PSI ne voit pas un changement du taux de base, et il faut un plan de remédiation.

Rapport complet : [`reports/rapport_validation.md`](reports/rapport_validation.md) · Fiche modèle et conditions d'utilisation : [`reports/model_card.md`](reports/model_card.md)

## Structure
```
model_risk/
├── data/raw/                  # 4 fichiers sources (UCI, German, Adult, Bank Marketing)
├── src/
│   ├── config.py              # chemins, graines, seuils d'alerte (hypothèses explicites)
│   ├── data.py                # chargement, attributs sensibles, découpage 60/20/20, dates Bank Marketing
│   ├── models.py              # candidats, Optuna, régularisation
│   ├── validation.py          # métriques, bootstrap, DeLong, calibration, seuil, correction de prévalence
│   ├── robustness.py          # perturbations et tests de monotonie
│   ├── explain.py             # SHAP, stabilité des explications
│   ├── fairness.py            # métriques par groupe, ratios, IC bootstrap
│   ├── drift.py               # PSI, KS, JS, classifieur de domaine, Page-Hinkley, PELT, feux
│   └── plots.py
├── run_pipeline.py            # exécute tout (≈ 25 min sur 4 CPU)
├── notebooks/                 # 01 → 05, exécutés
├── dashboard/app.py           # tableau de bord Streamlit (9 onglets, dont surveillance d'un lot CSV)
├── reports/                   # rapport de validation, model card, figures, tables, results.json
├── models/                    # champion calibré + références de surveillance (joblib)
├── mlflow.db                  # suivi MLflow des 7 candidats (mlflow ui --backend-store-uri sqlite:///mlflow.db)
└── tests/
```

## Reproduire
```bash
pip install -r requirements.txt
python run_pipeline.py            # --fast pour un essai rapide
python tools/build_notebooks.py && jupyter nbconvert --execute --inplace notebooks/*.ipynb
streamlit run dashboard/app.py
pytest tests/
```

## Limites
Données publiques anciennes et non marocaines ; la dérive UCI est **simulée** (scénarios documentés), seule Bank Marketing apporte une dérive réelle. Les seuils d'alerte et le ratio de coûts sont des hypothèses de gouvernance. L'analyse d'équité est descriptive : elle ne remplace ni une analyse juridique ni une analyse causale. Evidently n'est pas utilisé : les indicateurs de dérive sont implémentés directement (mêmes définitions) pour rester transparents et testables.
