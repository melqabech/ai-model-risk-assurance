"""Validation statistique : discrimination, calibration, seuil, incertitude, comparaison de modèles."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from . import config as C


def ece(y, p, n_bins=15):
    """Expected Calibration Error, bacs d'effectifs égaux."""
    y, p = np.asarray(y), np.asarray(p)
    q = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(q[1:-1], p, side="right"), 0, n_bins - 1)
    err = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            err += m.mean() * abs(y[m].mean() - p[m].mean())
    return err


def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metrics(y, p, thr=0.5):
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    yhat = (p >= thr).astype(int)
    auc = roc_auc_score(y, p)
    fn = ((yhat == 0) & (y == 1)).sum()
    fp = ((yhat == 1) & (y == 0)).sum()
    return {"auc": auc, "gini": 2 * auc - 1, "ks": ks_stat(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p), "ece": ece(y, p),
            "precision": precision_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat, zero_division=0),
            "f1": f1_score(y, yhat, zero_division=0), "flag_rate": yhat.mean(),
            "cost_per_client": (C.COST_FN * fn + C.COST_FP * fp) / len(y), "mean_pred": p.mean(), "obs_rate": y.mean()}


def _fast(y, p, thr):
    auc = roc_auc_score(y, p)
    yh = p >= thr
    tp = (yh & (y == 1)).sum()
    return {"auc": auc, "gini": 2 * auc - 1, "ks": ks_stat(y, p), "pr_auc": average_precision_score(y, p),
            "brier": float(((p - y) ** 2).mean()), "ece": ece(y, p), "recall": tp / max((y == 1).sum(), 1),
            "precision": tp / max(yh.sum(), 1)}


def bootstrap_ci(y, p, thr=0.5, n=C.N_BOOT, seed=C.SEED, keys=("auc", "gini", "ks", "pr_auc", "brier", "ece", "recall", "precision")):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    out = {k: [] for k in keys}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        m = _fast(y[i], p[i], thr)
        for k in keys:
            out[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}


# ---------- DeLong (Sun & Xu, 2014, version rapide) ----------
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong(y, p1, p2):
    y = np.asarray(y)
    order = np.argsort(-y, kind="stable")
    y = y[order]
    preds = np.vstack([np.asarray(p1)[order], np.asarray(p2)[order]])
    m = int(y.sum())
    n = len(y) - m
    tx = np.array([_midrank(r[:m]) for r in preds])
    ty = np.array([_midrank(r[m:]) for r in preds])
    tz = np.array([_midrank(r) for r in preds])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    diff = aucs[0] - aucs[1]
    se = np.sqrt(s[0, 0] + s[1, 1] - 2 * s[0, 1])
    z = diff / se if se > 0 else 0.0
    return {"auc_1": aucs[0], "auc_2": aucs[1], "diff": diff, "z": z, "p_value": 2 * stats.norm.sf(abs(z))}


# ---------- Calibration ----------
def hosmer_lemeshow(y, p, g=10):
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), g, labels=False)
    a = d.groupby("bin").agg(n=("y", "size"), obs=("y", "sum"), exp=("p", "sum"))
    hl = (((a.obs - a.exp) ** 2) / (a.exp * (1 - a.exp / a.n))).sum()
    return {"hl_stat": hl, "hl_p_value": stats.chi2.sf(hl, g - 2)}


def spiegelhalter(y, p):
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    num = ((y - p) * (1 - 2 * p)).sum()
    den = np.sqrt((((1 - 2 * p) ** 2) * p * (1 - p)).sum())
    z = num / den
    return {"spiegelhalter_z": z, "spiegelhalter_p": 2 * stats.norm.sf(abs(z))}


def calibration_slope(y, p):
    """Régression logistique de y sur logit(p) : intercept 0 et pente 1 si parfaitement calibré."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lg = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6).fit(lg, y)
    return {"cal_intercept": float(lr.intercept_[0]), "cal_slope": float(lr.coef_[0, 0])}


def calibration_report(y, p):
    return {**hosmer_lemeshow(y, p), **spiegelhalter(y, p), **calibration_slope(y, p), "ece": ece(y, p),
            "brier": brier_score_loss(y, p)}


def reliability_table(y, p, n_bins=10):
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=False)
    return d.groupby("bin").agg(p_mean=("p", "mean"), obs=("y", "mean"), n=("y", "size")).reset_index()


class Platt:
    def fit(self, p, y):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        self.lr = LogisticRegression(C=1e6).fit(np.log(p / (1 - p)).reshape(-1, 1), y)
        return self

    def transform(self, p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return self.lr.predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]


class Isotonic:
    def fit(self, p, y):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p, y)
        return self

    def transform(self, p):
        return self.iso.predict(p)


def best_threshold(y, p, cfn=C.COST_FN, cfp=C.COST_FP):
    grid = np.linspace(0.02, 0.9, 177)
    y = np.asarray(y)
    costs = [(cfn * ((p < t) & (y == 1)).sum() + cfp * ((p >= t) & (y == 0)).sum()) / len(y) for t in grid]
    i = int(np.argmin(costs))
    return float(grid[i]), pd.DataFrame({"threshold": grid, "cost_per_client": costs})


def prior_shift_adjust(p, pi_train, pi_new):
    """Correction bayésienne d'un changement de taux de base (Saerens et al., 2002)."""
    odds = p / (1 - p) * (pi_new / (1 - pi_new)) / (pi_train / (1 - pi_train))
    return odds / (1 + odds)
