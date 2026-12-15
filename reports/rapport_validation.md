# Rapport de validation indépendante — modèle de probabilité de défaut (UCI Default of Credit Card Clients)

*Structure inspirée de la Fed SR 11-7 (« Supervisory Guidance on Model Risk Management ») et du NIST AI RMF 1.0. Toutes les valeurs proviennent de `reports/tables/` et `reports/results.json`, régénérables par `python run_pipeline.py`.*

## 1. Périmètre et usage prévu
- **Modèle validé** : PD à un mois de titulaires de cartes de crédit (Random Forest, 400 arbres, calibration isotonique), seuil de décision 0,165.
- **Usage prévu** : priorisation d'actions préventives de recouvrement sur un portefeuille existant (score comportemental). **Hors périmètre** : octroi, PD réglementaire 12 mois, autre pays ou période.
- **Données** : 30 000 clients taïwanais, avril-septembre 2005, taux de défaut 22,1 %. 27 variables (23 d'origine hors `SEX` + 5 variables construites : utilisation, nombre et maximum de retards, ratio de paiement).
- **Échantillons** : entraînement 18 000, validation 6 000 (sélection, calibration, seuil), test 6 000 (évaluation finale).

## 2. Solidité conceptuelle
| Point examiné | Constat | Appréciation |
|---|---|---|
| Fuite de cible | aucune variable postérieure à la date d'observation ; `SEX` exclue | conforme |
| Sens économique | PD croissante avec `PAY_1` chez 83 % des clients (ICE), décroissante avec `LIMIT_BAL` chez 82 % ; plateau au-delà de 2 mois de retard | acceptable — pas de contrainte de monotonie explicite |
| Âge | effet en U faible (PD moyenne 22,8 % à 22 ans, 21,9 % à 30 ans, 23,2 % à 60 ans) | à documenter (variable sensible en crédit) |
| Complexité | gain de +2,8 pts d'AUC vs logistique (DeLong p < 0,001), mais perte d'interprétabilité native | justifié pour un usage de priorisation, avec SHAP |

## 3. Analyse des résultats (outcome analysis)
### 3.1 Discrimination
| Modèle (test) | AUC | Gini | KS | PR-AUC | Brier | ECE |
|---|---|---|---|---|---|---|
| Logistique | 0,750 | 0,499 | 0,395 | 0,509 | 0,142 | 1,7 % |
| Logistique L2 / L1 / EN | 0,749–0,750 | 0,499 | 0,395 | 0,508 | 0,142 | 1,6–1,7 % |
| Random Forest | 0,778 | 0,555 | 0,426 | 0,557 | 0,135 | 2,2 % |
| XGBoost | **0,783** | 0,566 | 0,426 | 0,562 | 0,135 | 1,3 % |
| LightGBM | 0,782 | 0,563 | 0,428 | 0,556 | 0,135 | 1,8 % |
| **Champion : RF + isotonique** | 0,777 [0,762 ; 0,792] | 0,554 | 0,423 | 0,537 | 0,136 | 1,9 % |

Stabilité (CV 5×2 sur l'entraînement) : écart-type de l'AUC ≈ 0,007 pour tous les modèles (`uci_credit_cv_stability.csv`), du même ordre que les écarts entre les trois ensembles d'arbres.

**Constat V-1 (modéré)** : le champion choisi sur la validation est significativement battu par XGBoost sur le test (ΔAUC = −0,006, p = 0,009). La différence n'a pas de conséquence métier (coût simulé 0,567 vs 0,558 par client) mais montre que le classement entre ensembles d'arbres n'est pas stable. *Recommandation* : figer la règle de choix avant d'observer le test, et privilégier le modèle le plus simple à performance équivalente.

### 3.2 Calibration
| Méthode (test) | Hosmer-Lemeshow p | Spiegelhalter p | Intercept | Pente | ECE |
|---|---|---|---|---|---|
| brute | 0,021 | 0,99 | −0,02 | 0,98 | 2,2 % |
| Platt | 0,009 | 0,56 | −0,07 | 0,95 | 2,2 % |
| **isotonique (retenue)** | **0,24** | 0,14 | −0,12 | 0,90 | **1,9 %** |

La méthode est choisie par validation croisée **à l'intérieur** de l'échantillon de validation (5 plis) pour ne pas sur-ajuster le calibrateur. La pente de 0,90 indique des PD légèrement trop dispersées aux extrêmes. **Constat V-2 (faible)** : la calibration isotonique produit des paliers (PD en escalier) ; acceptable pour une priorisation, à éviter pour un calcul de provision.

### 3.3 Seuil et coût
Le seuil 0,165 minimise le coût attendu (FN = 5, FP = 1) sur la validation ; au test il détecte 75,8 % des défauts pour 46,7 % de dossiers signalés. Le ratio de coûts est une **hypothèse** à remplacer par les coûts réels de recouvrement.

## 4. Analyse de sensibilité et robustesse
| Perturbation (test) | Niveau | AUC | ECE | Rappel |
|---|---|---|---|---|
| Référence | — | 0,777 | 1,9 % | 75,8 % |
| Valeurs manquantes (5 variables clés) | 30 % / 50 % | 0,770 / 0,766 | 2,2 % / 3,2 % | 73,4 % / 71,5 % |
| Valeurs extrêmes (×10 + 3σ) | 10 % | 0,764 | 2,8 % | 78,5 % |
| Bruit gaussien | 0,25 σ / 1 σ | 0,753 / 0,703 | 1,4 % / 4,4 % | 79,5 % / 91,6 % |
| Covariate shift (plafonds faibles) | α = −1 | 0,765 | 3,1 % | 81,4 % |
| Taux de défaut 50 % | — | 0,777 | **21,3 %** | 75,4 % |

**Constat V-3 (modéré)** : le modèle est sensible au bruit de mesure (−2,4 pts d'AUC pour 0,25 σ, feu orange). Le rappel augmente avec le bruit parce que les PD se dispersent et franchissent davantage le seuil : la hausse de rappel s'accompagne d'une baisse de précision. *Recommandation* : contrôles de qualité des données en entrée (bornes, valeurs manquantes) avant le scoring.

**Constat V-4 (élevé si la prévalence change)** : la calibration n'est pas robuste à un changement du taux de défaut. La correction de Saerens (ajustement des odds par le rapport des prévalences) ramène l'ECE de 21,3 % à 3,5 % au taux de 50 % (`uci_prior_shift_correction.csv`). *Recommandation* : suivre mensuellement le taux de défaut observé et déclencher la correction ou une recalibration.

Stabilité locale : un bruit de 5 % de l'écart-type sur toutes les variables modifie la PD de 2,4 points en moyenne et de plus de 5 points pour 16 % des clients.

## 5. Interprétabilité
Top 5 SHAP : `PAY_1`, `max_delay_6m`, `delay_count_6m`, `PAY_2`, `LIMIT_BAL`. Les explications sont stables entre ré-entraînements bootstrap (ρ de Spearman moyen 0,948, minimum 0,911 ; recouvrement moyen du top 10 : 64 %). Les PDP/ICE confirment un effet de seuil à 2 mois de retard. Deux décompositions locales (client le plus et le moins risqué) sont fournies (`10_shap_waterfall_*.png`).

## 6. Équité
| Attribut | Groupe vs référence | Écart de taux signalé [IC 95 %] | Écart de TPR | Ratio d'impact (acceptation) |
|---|---|---|---|---|
| Sexe | hommes vs femmes | +2,7 pts [0,3 ; 5,0] | +2,0 pts [−2,3 ; 6,0] | 0,95 |
| Âge | < 30 ans vs 30-45 | +6,5 pts [3,4 ; 9,5] | +4,1 pts [−1,4 ; 9,3] | 0,89 |
| Âge | > 45 ans vs 30-45 | — | — | **0,84** |
| Éducation | diplômés du supérieur vs université | −11,7 pts [−14,5 ; −9,0] | −2,6 pts | 1,24 |

Les écarts de taux de signalement suivent les écarts de taux de défaut observés (21,3 % femmes vs 23,4 % hommes ; 25,3 % chez les plus de 45 ans) ; les TPR ne diffèrent pas significativement et la calibration intra-groupe reste bonne (ECE 1,7 à 3 % pour les groupes > 900 clients). Aucun ratio ne passe sous 0,80. **Constat V-5 (faible)** : l'âge est une variable du modèle ; son usage doit être validé juridiquement pour le cas d'usage.

## 7. Suivi continu
Indicateurs et seuils retenus (`src/config.py`) : PSI 0,10 / 0,25 ; baisse d'AUC 2 / 5 pts ; ECE 2 % / 5 % ; hausse relative du Brier 10 % / 25 % ; baisse de rappel 5 / 10 pts ; ratio d'impact 0,80 / 0,70. Détecteurs séquentiels : Page-Hinkley (écart observé − prédit, AUC, PSI) et PELT.

La simulation (24 lots) montre que le PSI du score reste sous le seuil rouge même en concept drift (max 0,21), alors que l'AUC perd 7 points : **le PSI seul est insuffisant**. Le cas réel Bank Marketing confirme ce point (PSI du score souvent < 0,10 alors que la calibration s'effondre). Le classifieur de domaine est l'indicateur d'entrée le plus sensible (AUC 0,76 en fin de simulation, 1,0 sur Bank Marketing avec variables macro).

## 8. Synthèse des constats
| Id | Constat | Sévérité | Action |
|---|---|---|---|
| V-1 | Classement instable entre ensembles d'arbres | modérée | règle de sélection figée, préférer la simplicité |
| V-2 | Calibration isotonique en paliers | faible | Platt pour les usages de provisionnement |
| V-3 | Sensibilité au bruit de mesure | modérée | contrôles qualité en entrée |
| V-4 | Calibration non robuste au changement de prévalence | élevée en cas de choc | suivi mensuel + correction de prévalence / recalibration |
| V-5 | Âge utilisé comme variable | faible | revue juridique |

**Avis** : modèle **utilisable sous conditions** pour la priorisation du recouvrement, avec le dispositif de surveillance décrit et une revue au plus tard après 6 mois ou à la première alerte rouge.

## 9. Portabilité du cadre (même code, autres jeux)
| Jeu | Champion | AUC test | ECE | Ratio d'impact min. | Feux (discrimination / calibration / robustesse / équité) |
|---|---|---|---|---|---|
| UCI | RF + isotonique | 0,777 | 1,9 % | 0,84 | vert / vert / orange / vert |
| German Credit | LightGBM + isotonique | 0,749 [0,681 ; 0,813] | 4,2 % | 0,93 | vert / orange / vert / vert |
| Adult | LightGBM + isotonique | 0,929 | 0,8 % | 0,17 (âge < 30 ans), 0,37 (femmes) | vert / vert / rouge / rouge |

Sur German Credit, la logistique L2 obtient 0,797 au test : avec 200 observations de validation, la sélection et la calibration isotonique sont peu fiables. Sur Adult, les ratios d'impact très bas reflètent des taux de base très différents (revenu > 50 k$ : 11 % des femmes, 30 % des hommes ; 5 % des moins de 30 ans) : le cadre déclenche l'alerte, l'interprétation demande une analyse contextuelle.
