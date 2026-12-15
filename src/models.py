"""Modèles candidats : logistique (pénalisations L1 / L2 / Elastic Net), Random Forest, XGBoost, LightGBM."""
import warnings

import numpy as np
import optuna
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config as C

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)


def preprocessor(num, cat):
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)), cat),
    ], verbose_feature_names_out=False)


def _pipe(num, cat, est):
    return Pipeline([("prep", preprocessor(num, cat)), ("model", est)])


def candidates(num, cat, pos_rate):
    spw = (1 - pos_rate) / pos_rate
    return {
        "logit": _pipe(num, cat, LogisticRegression(C=1e4, max_iter=3000)),
        "logit_l2": _pipe(num, cat, LogisticRegression(penalty="l2", C=0.1, max_iter=3000)),
        "logit_l1": _pipe(num, cat, LogisticRegression(penalty="l1", solver="saga", C=0.1, max_iter=4000)),
        "logit_en": _pipe(num, cat, LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.1, max_iter=4000)),
        "random_forest": _pipe(num, cat, RandomForestClassifier(n_estimators=400, min_samples_leaf=20, max_features="sqrt",
                                                                 n_jobs=-1, random_state=C.SEED)),
        "xgboost": _pipe(num, cat, XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8,
                                                 colsample_bytree=0.8, eval_metric="logloss", n_jobs=4, random_state=C.SEED)),
        "lightgbm": _pipe(num, cat, LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15, subsample=0.8,
                                                   subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=C.SEED)),
    }


def tune_logit_C(pipe, X, y, grid=(0.001, 0.01, 0.1, 1, 10)):
    """Choix de C par validation croisée (5 plis) sur l'entraînement uniquement."""
    cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
    rows = []
    for c in grid:
        pipe.set_params(model__C=c)
        s = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=5)
        rows.append({"C": c, "cv_auc": s.mean(), "cv_std": s.std()})
    best = max(rows, key=lambda r: r["cv_auc"])
    pipe.set_params(model__C=best["C"])
    return pipe, rows


def tune_boosting(kind, num, cat, X, y, n_trials=C.OPTUNA_TRIALS):
    """Optuna (TPE) sur AUC en validation croisée 3 plis, entraînement uniquement."""
    cv = StratifiedKFold(3, shuffle=True, random_state=C.SEED)

    def make(t):
        p = dict(n_estimators=t.suggest_int("n_estimators", 150, 800, step=50),
                 learning_rate=t.suggest_float("learning_rate", 0.01, 0.15, log=True),
                 subsample=t.suggest_float("subsample", 0.6, 1.0),
                 colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                 reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10, log=True),
                 reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True))
        if kind == "xgboost":
            p.update(max_depth=t.suggest_int("max_depth", 2, 7), min_child_weight=t.suggest_float("min_child_weight", 1, 50, log=True))
            est = XGBClassifier(**p, eval_metric="logloss", n_jobs=4, random_state=C.SEED)
        else:
            p.update(num_leaves=t.suggest_int("num_leaves", 4, 63, log=True), min_child_samples=t.suggest_int("min_child_samples", 10, 200, log=True))
            est = LGBMClassifier(**p, subsample_freq=1, verbose=-1, random_state=C.SEED, n_jobs=4)
        return _pipe(num, cat, est)

    def obj(t):
        return cross_val_score(make(t), X, y, cv=cv, scoring="roc_auc").mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
    study.optimize(obj, n_trials=n_trials)
    best = make(optuna.trial.FixedTrial(study.best_params))
    return best, study


def predict(model, X):
    return model.predict_proba(X)[:, 1]
