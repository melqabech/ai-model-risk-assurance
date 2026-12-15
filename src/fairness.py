"""Audit d'équité par groupe. Un écart entre groupes est un signal à analyser, pas une preuve de discrimination."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C
from .validation import ece


def group_metrics(y, p, thr, groups: pd.Series):
    y, p = np.asarray(y), np.asarray(p)
    rows = []
    for g in sorted(groups.dropna().unique()):
        m = (groups == g).values
        yy, pp = y[m], p[m]
        yh = pp >= thr
        tp, fp = (yh & (yy == 1)).sum(), (yh & (yy == 0)).sum()
        fn, tn = (~yh & (yy == 1)).sum(), (~yh & (yy == 0)).sum()
        rows.append({"group": g, "n": int(m.sum()), "base_rate": yy.mean(), "mean_pd": pp.mean(),
                     "flag_rate": yh.mean(), "tpr": tp / max(tp + fn, 1), "fpr": fp / max(fp + tn, 1),
                     "ppv": tp / max(tp + fp, 1), "fnr": fn / max(tp + fn, 1),
                     "auc": roc_auc_score(yy, pp) if 0 < yy.mean() < 1 else np.nan, "ece": ece(yy, pp, 10)})
    return pd.DataFrame(rows)


def disparities(gm: pd.DataFrame, favourable_is_low_flag=True):
    """Ratios / écarts par rapport au groupe de référence (le plus grand).
    Pour le crédit, être signalé = défavorable ; le ratio d'impact compare les taux d'acceptation (1 - flag)."""
    ref = gm.loc[gm["n"].idxmax()]
    acc = 1 - gm["flag_rate"] if favourable_is_low_flag else gm["flag_rate"]
    acc_ref = 1 - ref["flag_rate"] if favourable_is_low_flag else ref["flag_rate"]
    out = gm[["group", "n"]].copy()
    out["reference"] = ref["group"]
    out["di_ratio_acceptance"] = acc / acc_ref
    out["tpr_diff"] = gm["tpr"] - ref["tpr"]
    out["fpr_diff"] = gm["fpr"] - ref["fpr"]
    out["ppv_diff"] = gm["ppv"] - ref["ppv"]
    out["calib_gap"] = (gm["mean_pd"] - gm["base_rate"])
    return out


def bootstrap_gap(y, p, thr, groups, a, b, n=500, seed=C.SEED):
    """IC 95 % des écarts de TPR, FPR et taux de signalement entre deux groupes."""
    rng = np.random.default_rng(seed)
    y, p, g = np.asarray(y), np.asarray(p), np.asarray(groups)
    res = {"tpr": [], "fpr": [], "flag": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        yy, pp, gg = y[i], p[i] >= thr, g[i]
        vals = {}
        for grp in (a, b):
            m = gg == grp
            vals[grp] = (pp[m & (yy == 1)].mean(), pp[m & (yy == 0)].mean(), pp[m].mean())
        res["tpr"].append(vals[a][0] - vals[b][0])
        res["fpr"].append(vals[a][1] - vals[b][1])
        res["flag"].append(vals[a][2] - vals[b][2])
    return {k: (float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in res.items()}
