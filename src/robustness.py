"""Tests de robustesse : perturbations contrôlées appliquées à l'échantillon de test, modèle inchangé."""
import numpy as np
import pandas as pd

from . import config as C
from .validation import metrics


def _num_scale(X, num):
    return X[num].std().replace(0, 1)


def missing_values(X, num, rate, rng, cols=None):
    X = X.copy()
    cols = cols or num
    for c in cols:
        X[c] = X[c].astype(float)
        X.loc[rng.random(len(X)) < rate, c] = np.nan
    return X


def extreme_values(X, cols, rate, rng, factor=10.0):
    X = X.copy()
    for c in cols:
        X[c] = X[c].astype(float)
        m = rng.random(len(X)) < rate
        X.loc[m, c] = X.loc[m, c] * factor + np.sign(X.loc[m, c].fillna(0) + 1e-9) * X[c].std() * 3
    return X


def gaussian_noise(X, num, sigma, rng):
    X = X.copy()
    s = _num_scale(X, num)
    for c in num:
        X[c] = X[c].astype(float) + rng.normal(0, sigma * s[c], len(X))
    return X


def covariate_shift(X, y, col, alpha, rng, n=None):
    """Rééchantillonnage pondéré w ∝ exp(alpha * z(col)) : modifie P(X) sans modifier P(Y|X)."""
    z = (X[col] - X[col].mean()) / X[col].std()
    w = np.exp(alpha * z.clip(-3, 3))
    w = w / w.sum()
    idx = rng.choice(len(X), size=n or len(X), replace=True, p=w)
    return X.iloc[idx], y.iloc[idx]


def prior_shift(X, y, target_rate, rng, n=None):
    """Rééchantillonnage pour un taux de défaut cible : modifie P(Y) en gardant P(X|Y)."""
    n = n or len(X)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    k = int(round(target_rate * n))
    idx = np.concatenate([rng.choice(pos, k, replace=True), rng.choice(neg, n - k, replace=True)])
    return X.iloc[idx], y.iloc[idx]


def run_all(score_fn, X, y, num, thr, key_cols, shift_cols, seed=C.SEED, reps=5):
    """score_fn(X) -> PD calibrées. Chaque perturbation est répétée `reps` fois (moyenne)."""
    rows = []

    def rec(test, level, Xp, yp):
        ms = metrics(yp, score_fn(Xp), thr)
        rows.append({"test": test, "level": level, **{k: ms[k] for k in ("auc", "brier", "ece", "recall", "precision", "flag_rate", "mean_pred", "obs_rate")}})

    rng = np.random.default_rng(seed)
    rec("référence", 0, X, y)
    for r in (0.05, 0.1, 0.2, 0.3, 0.5):
        for _ in range(reps):
            rec("valeurs manquantes (variables clés)", r, missing_values(X, num, r, rng, key_cols), y)
    for r in (0.01, 0.05, 0.1):
        for _ in range(reps):
            rec("valeurs extrêmes (x10 + 3σ)", r, extreme_values(X, key_cols, r, rng), y)
    for s in (0.05, 0.1, 0.25, 0.5, 1.0):
        for _ in range(reps):
            rec("bruit gaussien (σ × écart-type)", s, gaussian_noise(X, num, s, rng), y)
    for col in shift_cols:
        for a in (-1.0, -0.5, 0.5, 1.0):
            for _ in range(reps):
                rec(f"covariate shift ({col})", a, *covariate_shift(X, y, col, a, rng))
    for t in (0.10, 0.15, 0.30, 0.40, 0.50):
        for _ in range(reps):
            rec("changement du taux de défaut", t, *prior_shift(X, y, t, rng))
    df = pd.DataFrame(rows)
    return df.groupby(["test", "level"], sort=False).mean().reset_index()


def monotonicity_check(score_fn, X, col, values, n=2000, seed=C.SEED):
    """Solidité conceptuelle : on fait varier une variable toutes choses égales par ailleurs (ICE moyenne)
    et on compte la part de clients dont la PD évolue dans le sens attendu."""
    Xs = X.sample(min(n, len(X)), random_state=seed)
    preds = []
    for v in values:
        Xv = Xs.copy()
        Xv[col] = v
        preds.append(score_fn(Xv))
    P = np.vstack(preds)
    d = np.diff(P, axis=0)
    return {"col": col, "values": list(map(float, values)), "mean_pd": P.mean(axis=1).round(4).tolist(),
            "share_monotone_increasing": float((d >= -1e-6).all(axis=0).mean()),
            "share_monotone_decreasing": float((d <= 1e-6).all(axis=0).mean())}
