"""Chemins, graines et seuils de gouvernance (hypothèses explicites)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
TAB = REPORTS / "tables"
MODELS = ROOT / "models"
for p in (FIG, TAB, MODELS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOT = 1000            # bootstrap des intervalles de confiance
OPTUNA_TRIALS = 30
COST_FN, COST_FP = 5.0, 1.0   # hypothèse : un défaut non détecté coûte 5x un refus à tort

# Seuils d'alerte (feu tricolore). Conventions de place pour PSI ; les autres sont des choix de gouvernance.
ALERTS = {
    "psi": (0.10, 0.25),          # < 0,10 stable ; 0,10-0,25 à surveiller ; > 0,25 action
    "auc_drop": (0.02, 0.05),     # baisse absolue d'AUC vs référence
    "ece": (0.02, 0.05),          # erreur de calibration attendue
    "brier_rel_increase": (0.10, 0.25),
    "recall_drop": (0.05, 0.10),
    "di_ratio": (0.80, 0.70),     # règle des 4/5 (disparate impact) : < 0,80 orange, < 0,70 rouge
}
