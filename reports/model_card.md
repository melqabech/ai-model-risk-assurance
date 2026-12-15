# Fiche modèle (model card) et conditions d'utilisation

| Rubrique | Contenu |
|---|---|
| Nom | PD comportementale à 1 mois — cartes de crédit (UCI) |
| Version | 1.0 — pipeline `run_pipeline.py`, graine 42 |
| Algorithme | Random Forest (400 arbres, `min_samples_leaf` = 20) + calibration isotonique |
| Challenger | Régression logistique (AUC 0,750, interprétable) ; XGBoost (AUC 0,783) |
| Données d'apprentissage | 18 000 clients, Taïwan, avril-septembre 2005 ; taux de défaut 22,1 % |
| Variables | 27 (statuts de paiement, montants facturés et payés, plafond, âge, éducation, statut marital, 5 variables construites) ; `SEX` exclue |
| Sortie | PD calibrée ∈ [0, 1] ; signalement si PD ≥ 0,165 |
| Performance test | AUC 0,777 [0,762 ; 0,792], Gini 0,554, KS 0,423, Brier 0,136, ECE 1,9 %, rappel 75,8 % |

## Usage prévu
Priorisation d'actions préventives (relance, échéancier) sur des clients existants, avec revue humaine.

## Usages proscrits
- Décision automatique d'octroi ou de refus de crédit.
- Calcul de provisions IFRS 9 ou de fonds propres (horizon 1 mois, calibration en paliers).
- Application à une autre population (pays, produit, période) sans revalidation.

## Conditions d'utilisation
1. Contrôle qualité des entrées à chaque lot : taux de valeurs manquantes < 5 % par variable clé, bornes de plausibilité.
2. Surveillance mensuelle : PSI du score et des variables, classifieur de domaine, PD moyenne vs taux observé (dès que les étiquettes sont connues), AUC, ECE, rappel, ratios d'impact.
3. Alerte orange : analyse sous 1 mois. Alerte rouge (PSI > 0,25, baisse d'AUC > 5 pts, ECE > 5 %, ratio d'impact < 0,70) : recalibration ou correction de prévalence immédiate, revalidation sous 3 mois.
4. Revue annuelle complète, ou après tout changement de politique de crédit ou choc macroéconomique.

## Limites connues
- Données anciennes, d'une seule banque, sans dimension temporelle : la robustesse temporelle n'est pas démontrée sur ces données (le cas Bank Marketing montre qu'elle peut être très faible).
- Calibration sensible au taux de défaut (cf. constat V-4).
- Sensibilité au bruit de mesure (cf. constat V-3).
- Le classement entre ensembles d'arbres est instable (cf. constat V-1).
- L'analyse d'équité est descriptive ; l'âge est une variable du modèle.
