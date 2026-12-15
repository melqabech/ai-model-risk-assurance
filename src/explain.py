"""Interprétabilité : SHAP (global, local), dépendance partielle et stabilité des explications."""
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.base import clone

from . import config as C


def shap_values(pipe, X, n=3000, seed=C.SEED):
    Xs = X.sample(min(n, len(X)), random_state=seed)
    Z = pipe.named_steps["prep"].transform(Xs)
    names = list(pipe.named_steps["prep"].get_feature_names_out())
    ex = shap.TreeExplainer(pipe.named_steps["model"])
    sv = ex.shap_values(Z)
    if isinstance(sv, list):
        sv = sv[1]
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    base = ex.expected_value
    base = float(np.atleast_1d(base)[-1])
    return shap.Explanation(values=sv, base_values=np.full(len(Z), base), data=Z, feature_names=names), Xs


def importance(expl):
    return pd.Series(np.abs(expl.values).mean(axis=0), index=expl.feature_names).sort_values(ascending=False)


def shap_stability(pipe, Xtr, ytr, Xeval, n_boot=5, top=10, seed=C.SEED):
    """Ré-entraîne le modèle sur des échantillons bootstrap et compare les classements d'importance SHAP."""
    rng = np.random.default_rng(seed)
    imps = []
    for b in range(n_boot):
        i = rng.integers(0, len(Xtr), len(Xtr))
        m = clone(pipe).fit(Xtr.iloc[i], ytr.iloc[i])
        e, _ = shap_values(m, Xeval, n=250 if type(m.named_steps['model']).__name__.startswith('RandomForest') else 1500, seed=seed)
        imps.append(importance(e))
    df = pd.concat(imps, axis=1).fillna(0)
    df.columns = [f"boot_{b}" for b in range(n_boot)]
    rho = [spearmanr(df.iloc[:, a], df.iloc[:, b]).statistic for a in range(n_boot) for b in range(a + 1, n_boot)]
    tops = [set(df.iloc[:, a].nlargest(top).index) for a in range(n_boot)]
    jac = [len(tops[a] & tops[b]) / len(tops[a] | tops[b]) for a in range(n_boot) for b in range(a + 1, n_boot)]
    return df, {"spearman_mean": float(np.mean(rho)), "spearman_min": float(np.min(rho)),
                f"top{top}_jaccard_mean": float(np.mean(jac))}


def local_stability(score_fn, X, num, sigma=0.05, n=300, seed=C.SEED):
    """Sensibilité locale : variation de PD quand on bruite légèrement un client (σ = 5 % de l'écart-type)."""
    rng = np.random.default_rng(seed)
    Xs = X.sample(n, random_state=seed)
    base = score_fn(Xs)
    Xn = Xs.copy()
    for c in num:
        Xn[c] = Xn[c] + rng.normal(0, sigma * X[c].std(), n)
    d = np.abs(score_fn(Xn) - base)
    return {"mean_abs_pd_change": float(d.mean()), "p95_abs_pd_change": float(np.quantile(d, 0.95)),
            "share_grade_change_gt_5pts": float((d > 0.05).mean())}
