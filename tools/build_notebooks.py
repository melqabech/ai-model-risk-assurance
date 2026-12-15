"""Construit les 5 notebooks de présentation à partir des artefacts du pipeline.
Usage : python tools/build_notebooks.py && jupyter nbconvert --execute --inplace notebooks/*.ipynb"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbbuild import build, code, md  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "notebooks"

build(NB, "01_donnees_et_modeles.ipynb", [
    md("# 1. Données et construction des modèles de référence\n\nQuatre jeux : UCI (cas principal), German Credit et Adult (portabilité, équité), Bank Marketing (dérive réelle). "
       "Les attributs sensibles sont exclus des modèles. Découpage stratifié 60 / 20 / 20."),
    code('pd.DataFrame(R["data"]).T'),
    md("## Régularisation de la logistique (CV 5 plis sur l'entraînement)\nL1, L2 et Elastic Net atteignent la même AUC (≈ 0,763) dès C ≥ 0,1 : la pénalisation n'apporte pas de gain ici, "
       "les 27 variables étant peu nombreuses face à 18 000 observations."),
    code('tab("uci_credit_logit_regularization").round(4)'),
    md("## Optuna (XGBoost, LightGBM)"),
    code('R["uci"]["optuna"]'),
    code('tab("uci_credit_optuna_xgboost").sort_values("value", ascending=False).head(5).round(4)'),
    md("## Sélection sur la validation\nRègle : meilleure AUC, puis, parmi les modèles non significativement différents (DeLong p > 0,05), le mieux calibré."),
    code('tab("uci_credit_metrics_valid").round(4)'),
    code('R["uci"]["champion"], R["uci"]["contenders"], R["uci"]["challenger"]'),
])

build(NB, "02_validation_statistique_calibration.ipynb", [
    md("# 2. Validation statistique et calibration (échantillon de test)"),
    code('tab("uci_credit_metrics_test").round(4)'),
    code('tab("uci_credit_bootstrap_ci_test").round(4)'),
    code('fig("01_model_comparison.png")'),
    code('fig("02_roc_pr.png")'),
    md("## Tests de DeLong (champion vs autres)\nLe champion choisi sur la validation (RF) est battu de 0,6 point par XGBoost sur le test (p = 0,009) : "
       "l'écart entre ensembles d'arbres est du même ordre que la variabilité d'échantillonnage (constat V-1 du rapport)."),
    code('tab("uci_credit_delong_vs_champion").round(4)'),
    code('fig("05_cv_stability.png")'),
    md("## Calibration\nMéthode choisie par validation croisée à l'intérieur de la validation. L'isotonique passe le test de Hosmer-Lemeshow au test (p = 0,24)."),
    code('tab("uci_credit_calibration").round(4)'),
    code('fig("03_calibration.png")'),
    code('fig("04_threshold_cost.png")'),
])

build(NB, "03_robustesse_solidite_conceptuelle.ipynb", [
    md("# 3. Robustesse et solidité conceptuelle\n\nPerturbations appliquées au test, modèle inchangé (5 répétitions par niveau)."),
    code('tab("uci_credit_robustness").round(4)'),
    code('fig("06_robustness.png")'),
    md("Le changement de prévalence ne modifie pas l'AUC mais détruit la calibration ; la correction bayésienne des odds la restaure :"),
    code('tab("uci_prior_shift_correction").round(4)'),
    md("## Monotonie (ICE moyenne) et stabilité locale"),
    code('pd.DataFrame(R["uci"]["robustness"]["monotonicity"])[["col", "share_monotone_increasing", "share_monotone_decreasing", "mean_pd"]]'),
    code('fig("07_monotonicity.png")'),
    code('R["uci"]["robustness"]["local_stability"]'),
])

build(NB, "04_interpretabilite_equite.ipynb", [
    md("# 4. Interprétabilité et équité"),
    code('tab("uci_shap_importance").head(15)'),
    code('fig("08_shap_summary.png")'),
    code('fig("09_pdp_ice.png")'),
    code('fig("10_shap_waterfall_risque_eleve.png"); fig("10_shap_waterfall_risque_faible.png")'),
    md("## Stabilité des explications (5 ré-entraînements bootstrap)"),
    code('R["uci"]["explainability"]["shap_stability"]'),
    code('fig("11_shap_stability.png")'),
    md("## Équité par groupe\nUn écart entre groupes n'est pas, à lui seul, une preuve de discrimination : il faut le rapprocher des taux de base, des variables proxy et du besoin métier."),
    code('tab("uci_credit_fairness_groups").round(3)'),
    code('tab("uci_credit_fairness_gaps_ci").round(3)'),
    code('fig("12_fairness.png")'),
    md("## Portabilité : German Credit et Adult"),
    code('tab("german_credit_metrics_test").round(4)'),
    code('tab("adult_metrics_test").round(4)'),
    code('tab("adult_fairness_groups").round(3)'),
    code('tab("validation_scorecard")'),
    code('fig("16_validation_scorecard.png")'),
])

build(NB, "05_derive_et_surveillance.ipynb", [
    md("# 5. Détection de dérive et surveillance\n\n## Simulation de déploiement (UCI)\nLots 1-8 stables ; 9-16 data drift (clientèle plus jeune, plafonds plus faibles : P(X) change) ; "
       "17-24 concept drift (des clients sans retard font défaut : P(Y|X) change)."),
    code('tab("drift_simulation_batches").round(3)'),
    code('fig("13_drift_simulation.png")'),
    code('R["drift_simulation"]'),
    md("## Dérive réelle : Bank Marketing (mai 2008 → novembre 2010)\nValidation hors période vs validation croisée aléatoire :"),
    code('R["bank"]["random_split_cv_auc"]'),
    code('tab("bank_drift_by_quarter").round(3)'),
    code('fig("14_bank_real_drift.png")'),
    md("## Remédiations (étiquettes du trimestre précédent uniquement)"),
    code('tab("bank_remediation").round(3)'),
    code('fig("15_bank_remediation.png")'),
    md("**Conclusion** : surveiller les entrées (PSI, classifieur de domaine) et la performance différée (calibration, AUC) ; prévoir correction de prévalence, recalibration et ré-entraînement."),
])
print("notebooks écrits")
