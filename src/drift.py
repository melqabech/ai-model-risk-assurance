"""Détection de dérive : data drift (PSI, KS, Jensen-Shannon, test de classifieur), concept drift
(dégradation des métriques une fois les étiquettes connues) et détection de ruptures."""
import numpy as np
import pandas as pd
import ruptures as rpt
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

from . import config as C


def _bins(ref, n=10):
    q = np.unique(np.quantile(ref[~np.isnan(ref)], np.linspace(0, 1, n + 1)))
    q[0], q[-1] = -np.inf, np.inf
    return q


def _hist(x, edges):
    h = np.histogram(x[~np.isnan(x)], edges)[0].astype(float)
    return (h + 0.5) / (h.sum() + 0.5 * len(h))


def psi_num(ref, cur, n=10):
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    e = _bins(ref, n)
    a, b = _hist(ref, e), _hist(cur, e)
    return float(((b - a) * np.log(b / a)).sum())


def psi_cat(ref, cur):
    cats = sorted(set(pd.unique(ref)) | set(pd.unique(cur)), key=str)
    a = pd.Series(ref).value_counts().reindex(cats, fill_value=0).values + 0.5
    b = pd.Series(cur).value_counts().reindex(cats, fill_value=0).values + 0.5
    a, b = a / a.sum(), b / b.sum()
    return float(((b - a) * np.log(b / a)).sum())


def js_num(ref, cur, n=20):
    e = _bins(np.asarray(ref, float), n)
    return float(jensenshannon(_hist(np.asarray(ref, float), e), _hist(np.asarray(cur, float), e), base=2))


def feature_drift(Xref, Xcur, num, cat):
    rows = []
    for c in num:
        r, k = Xref[c].values.astype(float), Xcur[c].values.astype(float)
        ks = stats.ks_2samp(r[~np.isnan(r)], k[~np.isnan(k)])
        rows.append({"feature": c, "type": "num", "psi": psi_num(r, k), "ks": ks.statistic, "ks_p": ks.pvalue, "js": js_num(r, k)})
    for c in cat:
        tab = pd.crosstab(np.r_[np.zeros(len(Xref)), np.ones(len(Xcur))], np.r_[Xref[c].astype(str).values, Xcur[c].astype(str).values])
        chi = stats.chi2_contingency(tab)
        rows.append({"feature": c, "type": "cat", "psi": psi_cat(Xref[c].astype(str), Xcur[c].astype(str)), "ks": np.nan, "ks_p": chi.pvalue, "js": np.nan})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)


def domain_classifier_auc(Xref, Xcur, num, seed=C.SEED, n=4000):
    """Test à deux échantillons par classifieur : AUC ≈ 0,5 si les distributions sont indiscernables."""
    a = Xref[num].sample(min(n, len(Xref)), random_state=seed)
    b = Xcur[num].sample(min(n, len(Xcur)), random_state=seed)
    Z = pd.concat([a, b])
    d = np.r_[np.zeros(len(a)), np.ones(len(b))]
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=100, random_state=seed), Z, d, cv=3, method="predict_proba")[:, 1]
    return float(roc_auc_score(d, p))


def page_hinkley(series, delta=0.005, lam=0.05, increase=True):
    """Détecte une hausse (ou baisse) persistante de la moyenne d'une série de métriques."""
    x = np.asarray(series, float) * (1 if increase else -1)
    mean, cum, mn, alarms = 0.0, 0.0, 0.0, []
    for t, v in enumerate(x, 1):
        mean += (v - mean) / t
        cum += v - mean - delta
        mn = min(mn, cum)
        if cum - mn > lam:
            alarms.append(t - 1)
            mean, cum, mn = 0.0, 0.0, 0.0
    return alarms


def pelt_breaks(series, pen=None):
    x = np.asarray(series, float).reshape(-1, 1)
    pen = pen if pen is not None else 3 * np.var(x) * np.log(len(x))
    return [b for b in rpt.Pelt(model="l2", min_size=2).fit(x).predict(pen=pen) if b < len(x)]


def light(value, thresholds, higher_is_worse=True):
    lo, hi = thresholds
    if not higher_is_worse:
        return "rouge" if value < hi else ("orange" if value < lo else "vert")
    return "rouge" if value > hi else ("orange" if value > lo else "vert")
