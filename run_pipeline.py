"""Pipeline complet AI Model Risk & Assurance.

Usage : python run_pipeline.py [--fast]
Produit reports/tables/*.csv, reports/figures/*.png, reports/results.json, models/*.joblib et mlruns/.
"""
import argparse
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import partial_dependence
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score

from src import config as C
from src import data as D
from src import drift as DR
from src import explain as EX
from src import fairness as FA
from src import models as M
from src import robustness as RB
from src import validation as V
from src.plots import LIGHT, PALETTE, plt, save

warnings.filterwarnings("ignore")
RESULTS = {}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def tab(df, name):
    df.to_csv(C.TAB / f"{name}.csv", index=False)
    return df


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


# =====================================================================================
# 1. Construction, sélection, calibration (générique : appliqué aux 3 jeux non temporels)
# =====================================================================================
def build_and_validate(ds, n_trials, mlflow_on=False, cv_stability=True):
    name = ds.name
    tr, va, te = D.split(ds)
    Xtr, Xva, Xte = ds.X.loc[tr], ds.X.loc[va], ds.X.loc[te]
    ytr, yva, yte = ds.y.loc[tr], ds.y.loc[va], ds.y.loc[te]
    cands = M.candidates(ds.num, ds.cat, ytr.mean())
    reg_rows = []
    for k in ("logit_l2", "logit_l1", "logit_en"):
        cands[k], rows = M.tune_logit_C(cands[k], Xtr, ytr)
        reg_rows += [{"model": k, **r} for r in rows]
    tab(pd.DataFrame(reg_rows), f"{name}_logit_regularization")
    studies = {}
    for k in ("xgboost", "lightgbm"):
        cands[k], st = M.tune_boosting(k, ds.num, ds.cat, Xtr, ytr, n_trials)
        studies[k] = {"best_cv_auc": st.best_value, "best_params": st.best_params}
        tab(st.trials_dataframe()[["number", "value"] + [c for c in st.trials_dataframe().columns if c.startswith("params_")]], f"{name}_optuna_{k}")
    fitted, pva, pte = {}, {}, {}
    for k, m in cands.items():
        t = time.time()
        fitted[k] = m.fit(Xtr, ytr)
        pva[k], pte[k] = M.predict(m, Xva), M.predict(m, Xte)
        log(f"{name} {k}: AUC valid {V.metrics(yva, pva[k])['auc']:.4f} ({time.time() - t:.1f}s)")

    # Sélection multicritère sur la validation : AUC d'abord ; si l'écart avec le meilleur modèle est non
    # significatif (DeLong p > 0,05) on préfère le modèle le mieux calibré (Brier le plus faible).
    val_rows = [{"model": k, **V.metrics(yva, pva[k])} for k in cands]
    vdf = pd.DataFrame(val_rows).sort_values("auc", ascending=False)
    best = vdf.iloc[0]["model"]
    contenders = [k for k in vdf.model if k == best or V.delong(yva, pva[best], pva[k])["p_value"] > 0.05]
    champion = min(contenders, key=lambda k: V.metrics(yva, pva[k])["brier"])
    challenger = vdf[vdf.model.str.startswith("logit")].iloc[0]["model"]
    tab(vdf, f"{name}_metrics_valid")

    # Calibration : choix par validation croisée interne à l'échantillon de validation (5 plis)
    cal_rows = []
    skf = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
    p = pva[champion]
    oof = {"brut": p.copy(), "platt": np.zeros_like(p), "isotonique": np.zeros_like(p)}
    for a, b in skf.split(p, yva):
        oof["platt"][b] = V.Platt().fit(p[a], yva.values[a]).transform(p[b])
        oof["isotonique"][b] = V.Isotonic().fit(p[a], yva.values[a]).transform(p[b])
    for k, v in oof.items():
        cal_rows.append({"method": k, "sample": "validation (OOF)", **V.calibration_report(yva.values, v)})
    cal_choice = min(("brut", "platt", "isotonique"), key=lambda k: V.ece(yva.values, oof[k]) + V.metrics(yva, oof[k])["brier"])
    calib = None if cal_choice == "brut" else (V.Platt() if cal_choice == "platt" else V.Isotonic()).fit(p, yva.values)

    def score(X, model=fitted[champion], cal=calib):
        raw = M.predict(model, X)
        return raw if cal is None else cal.transform(raw)

    p_cal_va = oof[cal_choice]
    thr, cost_curve = V.best_threshold(yva.values, p_cal_va)
    tab(cost_curve, f"{name}_threshold_cost_curve")
    p_cal_te = score(Xte)
    for k, cal in (("brut", None), ("platt", V.Platt().fit(p, yva.values)), ("isotonique", V.Isotonic().fit(p, yva.values))):
        pt = pte[champion] if cal is None else cal.transform(pte[champion])
        cal_rows.append({"method": k, "sample": "test", **V.calibration_report(yte.values, pt)})
    tab(pd.DataFrame(cal_rows), f"{name}_calibration")

    # Évaluation finale sur le test : tous les modèles (bruts) + champion calibré
    test_rows, ci_rows = [], []
    for k in cands:
        test_rows.append({"model": k, **V.metrics(yte, pte[k], thr)})
    test_rows.append({"model": f"{champion} + {cal_choice}", **V.metrics(yte, p_cal_te, thr)})
    tdf = tab(pd.DataFrame(test_rows), f"{name}_metrics_test")
    for k in list(cands) + ["champion_calibré"]:
        pp = p_cal_te if k == "champion_calibré" else pte[k]
        ci = V.bootstrap_ci(yte.values, pp, thr, n=C.N_BOOT if name != "adult" else 400)
        ci_rows.append({"model": k, **{f"{m}_lo": v[0] for m, v in ci.items()}, **{f"{m}_hi": v[1] for m, v in ci.items()}})
    tab(pd.DataFrame(ci_rows), f"{name}_bootstrap_ci_test")
    dl = [{"model": k, **V.delong(yte.values, pte[champion], pte[k])} for k in cands if k != champion]
    tab(pd.DataFrame(dl), f"{name}_delong_vs_champion")

    # Stabilité : AUC en validation croisée répétée 5x2 sur l'entraînement
    stab = None
    if cv_stability:
        rs = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=C.SEED)
        srows = []
        for k, m in cands.items():
            s = cross_val_score(clone(m), Xtr, ytr, cv=rs, scoring="roc_auc", n_jobs=2)
            srows += [{"model": k, "fold": i, "auc": v} for i, v in enumerate(s)]
        stab = tab(pd.DataFrame(srows), f"{name}_cv_stability")

    if mlflow_on:
        try:
            import mlflow
            mlflow.set_tracking_uri(f"sqlite:///{C.ROOT / 'mlflow.db'}")
            mlflow.set_experiment(f"model_risk_{name}")
            for k, m in cands.items():
                with mlflow.start_run(run_name=k):
                    prm = m.named_steps["model"].get_params()
                    mlflow.log_params({p_: v for p_, v in prm.items() if isinstance(v, (int, float, str)) and v is not None})
                    mlflow.log_metrics({f"valid_{a}": float(b) for a, b in V.metrics(yva, pva[k]).items()})
                    mlflow.log_metrics({f"test_{a}": float(b) for a, b in V.metrics(yte, pte[k], thr).items()})
                    mlflow.set_tag("role", "champion" if k == champion else ("challenger" if k == challenger else "candidate"))
        except Exception as e:  # MLflow est optionnel
            log(f"MLflow ignoré : {e}")

    return dict(name=name, ds=ds, idx=(tr, va, te), fitted=fitted, pva=pva, pte=pte, champion=champion,
                challenger=challenger, calib=calib, cal_choice=cal_choice, thr=thr, score=score, p_cal_te=p_cal_te,
                vdf=vdf, tdf=tdf, studies=studies, stab=stab, contenders=contenders)


def fairness_block(res, attrs):
    ds = res["ds"]
    te = res["idx"][2]
    out, rows_gap = [], []
    for a in attrs:
        g = ds.sensitive.loc[te, a].reset_index(drop=True)
        gm = FA.group_metrics(ds.y.loc[te].values, res["p_cal_te"], res["thr"], g)
        dis = FA.disparities(gm, favourable_is_low_flag=(ds.name != "adult"))
        gm.insert(0, "attribute", a)
        out.append(gm.merge(dis.drop(columns=["n"]), on="group"))
        grp = gm.sort_values("n", ascending=False)["group"].tolist()
        if len(grp) >= 2:
            bg = FA.bootstrap_gap(ds.y.loc[te].values, res["p_cal_te"], res["thr"], g.values, grp[1], grp[0])
            rows_gap.append({"attribute": a, "group": grp[1], "reference": grp[0],
                             **{f"{k}_gap": v[0] for k, v in bg.items()}, **{f"{k}_lo": v[1] for k, v in bg.items()}, **{f"{k}_hi": v[2] for k, v in bg.items()}})
    f = tab(pd.concat(out), f"{res['name']}_fairness_groups")
    gaps = tab(pd.DataFrame(rows_gap), f"{res['name']}_fairness_gaps_ci")
    return f, gaps


# =====================================================================================
# 2. Figures du cas principal
# =====================================================================================
def figs_main(res):
    ds, (tr, va, te) = res["ds"], res["idx"]
    yte = ds.y.loc[te].values
    name = res["name"]
    ci = pd.read_csv(C.TAB / f"{name}_bootstrap_ci_test.csv").set_index("model")
    tdf = res["tdf"].set_index("model")
    order = list(res["fitted"])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for j, (m, lab) in enumerate((("auc", "AUC-ROC"), ("brier", "Brier"), ("ece", "ECE"))):
        vals = [tdf.loc[k, m] for k in order]
        lo = [ci.loc[k, f"{m}_lo"] for k in order]
        hi = [ci.loc[k, f"{m}_hi"] for k in order]
        cols = [PALETTE[1] if k == res["champion"] else PALETTE[0] for k in order]
        ax[j].barh(order, vals, color=cols, xerr=[np.subtract(vals, lo), np.subtract(hi, vals)], capsize=3)
        ax[j].set_title(f"{lab} (test, IC 95 %)")
        if m == "auc":
            ax[j].set_xlim(min(lo) - 0.02, max(hi) + 0.01)
    save(fig, "01_model_comparison.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for k in order:
        f, t, _ = roc_curve(yte, res["pte"][k])
        ax[0].plot(f, t, lw=1.2, label=f"{k} ({tdf.loc[k, 'auc']:.3f})")
        pr, rc, _ = precision_recall_curve(yte, res["pte"][k])
        ax[1].plot(rc, pr, lw=1.2, label=f"{k} ({tdf.loc[k, 'pr_auc']:.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs", title="Courbes ROC (test)")
    ax[1].axhline(yte.mean(), color="k", ls="--", lw=0.8)
    ax[1].set(xlabel="Rappel", ylabel="Précision", title="Courbes précision-rappel (test)")
    ax[0].legend(fontsize=7.5)
    ax[1].legend(fontsize=7.5)
    save(fig, "02_roc_pr.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    p_raw = res["pte"][res["champion"]]
    pv = res["pva"][res["champion"]]
    yv = ds.y.loc[va].values
    variants = {"brut": p_raw, "platt": V.Platt().fit(pv, yv).transform(p_raw), "isotonique": V.Isotonic().fit(pv, yv).transform(p_raw)}
    for k, p in variants.items():
        rt = V.reliability_table(yte, p, 10)
        ax[0].plot(rt.p_mean, rt.obs, "o-", label=f"{k} (ECE {V.ece(yte, p):.3f})")
    lg = res["pte"]["logit"]
    rt = V.reliability_table(yte, lg, 10)
    ax[0].plot(rt.p_mean, rt.obs, "s--", alpha=0.6, label=f"logit brut (ECE {V.ece(yte, lg):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(xlabel="PD prédite moyenne (décile)", ylabel="Taux observé", title=f"Diagramme de fiabilité — {res['champion']} (test)")
    ax[0].legend(fontsize=8)
    ax[1].hist(variants[res["cal_choice"]][yte == 0], bins=40, alpha=0.6, density=True, label="non-défaut")
    ax[1].hist(variants[res["cal_choice"]][yte == 1], bins=40, alpha=0.6, density=True, label="défaut")
    ax[1].axvline(res["thr"], color="k", ls="--", label=f"seuil coût {res['thr']:.3f}")
    ax[1].set(xlabel="PD calibrée", title="Distribution des PD calibrées (test)")
    ax[1].legend(fontsize=8)
    save(fig, "03_calibration.png")

    cc = pd.read_csv(C.TAB / f"{name}_threshold_cost_curve.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(cc.threshold, cc.cost_per_client)
    ax.axvline(res["thr"], color=PALETTE[1], ls="--", label=f"optimum validation = {res['thr']:.3f}")
    ax.axvline(0.5, color="grey", ls=":", label="seuil 0,5")
    ax.set(xlabel="Seuil de PD", ylabel="Coût moyen par client (FN = 5, FP = 1)", title="Choix du seuil sur la validation")
    ax.legend()
    save(fig, "04_threshold_cost.png")

    if res["stab"] is not None:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        s = res["stab"]
        ax.boxplot([s[s.model == k].auc for k in order], tick_labels=order, vert=False)
        ax.set(xlabel="AUC (validation croisée 5×2, entraînement)", title="Stabilité de la performance entre échantillons")
        save(fig, "05_cv_stability.png")


# =====================================================================================
# 3. Simulation de déploiement avec dérive (cas principal)
# =====================================================================================
def drift_simulation(res, n_batches=24, batch=1500, seed=C.SEED):
    ds, (tr, va, te) = res["ds"], res["idx"]
    rng = np.random.default_rng(seed)
    Xte, yte = ds.X.loc[te].reset_index(drop=True), ds.y.loc[te].reset_index(drop=True)
    Xref = ds.X.loc[va]
    s_ref = res["score"](Xref)
    p_ref_rate = s_ref.mean()
    auc_ref = V.metrics(ds.y.loc[va], s_ref)["auc"]
    rec_ref = V.metrics(ds.y.loc[va], s_ref, res["thr"])["recall"]
    brier_ref = V.metrics(ds.y.loc[va], s_ref)["brier"]
    rows, feat_rows = [], []
    for b in range(n_batches):
        if b < 8:
            phase, alpha, flip = "1. stable", 0.0, 0.0
        elif b < 16:
            phase, alpha, flip = "2. data drift", 0.15 * (b - 7), 0.0
        else:
            phase, alpha, flip = "3. concept drift", 1.2, 0.03 + 0.015 * (b - 16)
        # data drift : clientèle plus jeune et à plafonds plus faibles (P(X) change, P(Y|X) inchangé)
        z = -(Xte["LIMIT_BAL"] - Xte["LIMIT_BAL"].mean()) / Xte["LIMIT_BAL"].std() - 0.5 * (Xte["AGE"] - Xte["AGE"].mean()) / Xte["AGE"].std()
        w = np.exp(alpha * z.clip(-3, 3))
        idx = rng.choice(len(Xte), batch, replace=True, p=w / w.sum())
        Xb, yb = Xte.iloc[idx].reset_index(drop=True), yte.iloc[idx].reset_index(drop=True).copy()
        # concept drift : choc économique, des clients sans retard récent font défaut (P(Y|X) change)
        if flip > 0:
            m = (Xb["PAY_1"] <= 0) & (yb == 0) & (rng.random(batch) < flip)
            yb[m] = 1
        p = res["score"](Xb)
        mt = V.metrics(yb, p, res["thr"])
        fd = DR.feature_drift(Xref, Xb, ds.num, ds.cat)
        rows.append({"batch": b + 1, "phase": phase, "score_psi": DR.psi_num(s_ref, p),
                     "max_feature_psi": fd.psi.max(), "top_drift_feature": fd.iloc[0].feature,
                     "n_features_ks_signif": int((fd.ks_p < 0.01 / len(fd)).sum()),
                     "domain_auc": DR.domain_classifier_auc(Xref, Xb, ds.num, n=1500),
                     "mean_pd": p.mean(), "obs_rate": yb.mean(), **{k: mt[k] for k in ("auc", "brier", "ece", "recall", "precision", "flag_rate")}})
        for _, r in fd.head(30).iterrows():
            feat_rows.append({"batch": b + 1, "feature": r.feature, "psi": r.psi})
    sim = pd.DataFrame(rows)
    # Feux tricolores
    sim["light_psi"] = [DR.light(v, C.ALERTS["psi"]) for v in sim.score_psi]
    sim["light_auc"] = [DR.light(auc_ref - v, C.ALERTS["auc_drop"]) for v in sim.auc]
    sim["light_ece"] = [DR.light(v, C.ALERTS["ece"]) for v in sim.ece]
    sim["light_recall"] = [DR.light(rec_ref - v, C.ALERTS["recall_drop"]) for v in sim.recall]
    sim["light_brier"] = [DR.light(v / brier_ref - 1, C.ALERTS["brier_rel_increase"]) for v in sim.brier]
    sim["calib_gap"] = sim.obs_rate - sim.mean_pd
    ph_gap = DR.page_hinkley(sim.calib_gap.values, delta=0.005, lam=0.04)
    ph_auc = DR.page_hinkley(sim.auc.values, delta=0.002, lam=0.03, increase=False)
    ph_psi = DR.page_hinkley(sim.score_psi.values, delta=0.005, lam=0.05)
    breaks_auc = DR.pelt_breaks(sim.auc.values)
    breaks_gap = DR.pelt_breaks(sim.calib_gap.values)
    tab(sim, "drift_simulation_batches")
    tab(pd.DataFrame(feat_rows), "drift_simulation_feature_psi")
    det = {"reference": {"auc": auc_ref, "recall": rec_ref, "brier": brier_ref, "mean_pd": p_ref_rate},
           "page_hinkley_calib_gap_alarms_batch": [int(i) + 1 for i in ph_gap],
           "page_hinkley_auc_alarms_batch": [int(i) + 1 for i in ph_auc],
           "page_hinkley_score_psi_alarms_batch": [int(i) + 1 for i in ph_psi],
           "pelt_auc_breaks_after_batch": [int(i) for i in breaks_auc],
           "pelt_calib_gap_breaks_after_batch": [int(i) for i in breaks_gap],
           "first_red_psi": int(sim.loc[sim.light_psi == "rouge", "batch"].min()) if (sim.light_psi == "rouge").any() else None,
           "first_orange_psi": int(sim.loc[sim.light_psi != "vert", "batch"].min()) if (sim.light_psi != "vert").any() else None,
           "first_red_auc": int(sim.loc[sim.light_auc == "rouge", "batch"].min()) if (sim.light_auc == "rouge").any() else None,
           "first_red_ece": int(sim.loc[sim.light_ece == "rouge", "batch"].min()) if (sim.light_ece == "rouge").any() else None}

    fig, ax = plt.subplots(2, 3, figsize=(14, 6.6), sharex=True)
    spans = [(0.5, 8.5, "#e9f5ee"), (8.5, 16.5, "#fdf1e3"), (16.5, 24.5, "#fbe4e6")]

    def shade(a):
        for x0, x1, c in spans:
            a.axvspan(x0, x1, color=c, zorder=0)
    panels = [("score_psi", "PSI du score", C.ALERTS["psi"]), ("max_feature_psi", "PSI max. des variables", C.ALERTS["psi"]),
              ("domain_auc", "AUC du classifieur de domaine", None), ("auc", "AUC-ROC", None), ("ece", "ECE", C.ALERTS["ece"]), ("calib_gap", "Taux observé − PD moyenne", None)]
    for a, (col, lab, th) in zip(ax.ravel(), panels):
        shade(a)
        a.plot(sim.batch, sim[col], "o-", ms=3.5, color=PALETTE[2])
        if th:
            a.axhline(th[0], color=LIGHT["orange"], ls="--", lw=1)
            a.axhline(th[1], color=LIGHT["rouge"], ls="--", lw=1)
        if col == "auc":
            a.axhline(auc_ref - C.ALERTS["auc_drop"][1], color=LIGHT["rouge"], ls="--", lw=1)
            for bk in breaks_auc:
                a.axvline(bk + 0.5, color="k", lw=1, ls=":")
        if col == "calib_gap":
            for al in ph_gap:
                a.axvline(al + 1, color=LIGHT["rouge"], lw=1.5)
        a.set_title(lab)
    for a in ax[1]:
        a.set_xlabel("Lot mensuel simulé (1 500 dossiers)")
    fig.suptitle("Simulation de déploiement : stable (vert) → data drift (orange) → concept drift (rouge)", fontweight="bold")
    save(fig, "13_drift_simulation.png")
    return sim, det


# =====================================================================================
# 4. Dérive réelle : Bank Marketing (mai 2008 -> nov. 2010)
# =====================================================================================
def bank_real_drift(n_trials):
    ds = D.load_bank()
    per = ds.period
    q = pd.PeriodIndex(per, freq="M").asfreq("Q").astype(str)
    train_m = per <= "2008-07"
    valid_m = per == "2008-08"
    Xtr, ytr, Xva, yva = ds.X[train_m], ds.y[train_m], ds.X[valid_m], ds.y[valid_m]
    macro = ["emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed"]
    variants = {"avec variables macro": (ds.num, ds.cat), "sans variables macro": ([c for c in ds.num if c not in macro], ds.cat)}
    out_rows, feat, remed = [], [], []
    quarters = sorted(set(q[per >= "2008-09"]))
    models = {}
    for vname, (num, cat) in variants.items():
        mdl = M.candidates(num, cat, ytr.mean())["lightgbm"]
        mdl.set_params(model__n_estimators=300, model__learning_rate=0.03, model__min_child_samples=50)
        mdl.fit(Xtr[num + cat], ytr)
        models[vname] = (mdl, num, cat)
        pv = M.predict(mdl, Xva[num + cat])
        cal = V.Platt().fit(pv, yva.values)
        thr, _ = V.best_threshold(yva.values, cal.transform(pv), cfn=C.COST_FN, cfp=C.COST_FP)
        s_ref = cal.transform(pv)
        ref = V.metrics(yva, s_ref, thr)
        out_rows.append({"variant": vname, "period": "2008-08 (validation)", "n": len(yva), **{k: ref[k] for k in ("auc", "brier", "ece", "recall", "mean_pred", "obs_rate")}, "score_psi": 0.0, "domain_auc": 0.5})
        prev = (Xva, yva)
        for qq in quarters:
            m = (q == qq) & (per >= "2008-09")
            if m.sum() < 150:
                continue
            Xq, yq = ds.X[m], ds.y[m]
            p = cal.transform(M.predict(mdl, Xq[num + cat]))
            mt = V.metrics(yq, p, thr)
            out_rows.append({"variant": vname, "period": qq, "n": int(m.sum()), **{k: mt[k] for k in ("auc", "brier", "ece", "recall", "mean_pred", "obs_rate")},
                             "score_psi": DR.psi_num(s_ref, p), "domain_auc": DR.domain_classifier_auc(Xva, Xq, [c for c in num], n=1500)})
            if vname == "avec variables macro":
                fd = DR.feature_drift(Xva, Xq, ds.num, ds.cat)
                for _, r in fd.iterrows():
                    feat.append({"period": qq, "feature": r.feature, "psi": r.psi, "ks": r.ks})
            # Remédiations utilisant uniquement les étiquettes du trimestre précédent (délai d'observation réaliste)
            Xp, yp = prev
            pp_raw = M.predict(mdl, Xp[num + cat])
            p_raw = M.predict(mdl, Xq[num + cat])
            prior_adj = V.prior_shift_adjust(p, s_ref.mean(), max(min(yp.mean(), 0.95), 0.01))
            recal = V.Platt().fit(pp_raw, yp.values).transform(p_raw) if yp.nunique() == 2 else p
            for rname, pr in (("aucune", p), ("correction du taux de base", prior_adj), ("recalibration (trimestre précédent)", recal)):
                mm = V.metrics(yq, pr, thr)
                remed.append({"variant": vname, "period": qq, "remediation": rname, **{k: mm[k] for k in ("auc", "brier", "ece", "mean_pred", "obs_rate")}})
            prev = (Xq, yq)
    # Ré-entraînement sur fenêtre glissante (toutes les données étiquetées antérieures au trimestre)
    num, cat = variants["sans variables macro"]
    for qq in quarters:
        m = (q == qq) & (per >= "2008-09")
        if m.sum() < 150:
            continue
        past = (q < qq)
        if ds.y[past].nunique() < 2:
            continue
        mdl = M.candidates(num, cat, ds.y[past].mean())["lightgbm"].set_params(model__n_estimators=300, model__learning_rate=0.03, model__min_child_samples=50)
        mdl.fit(ds.X.loc[past, num + cat], ds.y[past])
        p = M.predict(mdl, ds.X.loc[m, num + cat])
        mm = V.metrics(ds.y[m], p)
        remed.append({"variant": "sans variables macro", "period": qq, "remediation": "ré-entraînement (historique cumulé)", **{k: mm[k] for k in ("auc", "brier", "ece", "mean_pred", "obs_rate")}})
    bank = tab(pd.DataFrame(out_rows), "bank_drift_by_quarter")
    feat = tab(pd.DataFrame(feat), "bank_feature_drift_by_quarter")
    remed = tab(pd.DataFrame(remed), "bank_remediation")
    monthly = pd.DataFrame({"period": per, "y": ds.y, "euribor3m": ds.X["euribor3m"], "nr_employed": ds.X["nr_employed"]}).groupby("period").agg(n=("y", "size"), rate=("y", "mean"), euribor3m=("euribor3m", "mean"), nr_employed=("nr_employed", "mean")).reset_index()
    tab(monthly, "bank_monthly_profile")

    fig, ax = plt.subplots(2, 2, figsize=(12, 6.8))
    a = ax[0, 0]
    a.bar(monthly.period, monthly.n, color=PALETTE[0], alpha=0.5)
    a.set_ylabel("Appels")
    a2 = a.twinx()
    a2.plot(monthly.period, monthly.rate, "o-", color=PALETTE[1], ms=3)
    a2.set_ylabel("Taux de souscription", color=PALETTE[1])
    a.set_title("Volume et taux de souscription par mois")
    a.tick_params(axis="x", rotation=90, labelsize=7)
    a = ax[0, 1]
    top = feat.groupby("feature").psi.max().nlargest(6).index
    for f in top:
        d = feat[feat.feature == f]
        a.plot(d.period, d.psi.clip(lower=0.01, upper=10), "o-", ms=3, label=f)
    a.axhline(0.25, color=LIGHT["rouge"], ls="--", lw=1)
    a.set_yscale("log")
    a.set_title("PSI des variables vs août 2008 (échelle log)")
    a.legend(fontsize=7)
    a.tick_params(axis="x", rotation=45)
    for j, (col, lab) in enumerate((("auc", "AUC-ROC"), ("obs_rate", None))):
        a = ax[1, j]
        for k, vname in enumerate(variants):
            d = bank[(bank.variant == vname)]
            if col == "auc":
                a.plot(d.period, d.auc, "o-", ms=3, label=vname)
            else:
                a.plot(d.period, d.mean_pred, "o--", ms=3, color=PALETTE[k], label=f"PD moyenne — {vname}")
        if col == "obs_rate":
            d = bank[bank.variant == "avec variables macro"]
            a.plot(d.period, d.obs_rate, "ks-", ms=4, label="taux observé")
            a.set_title("Calibration dans le temps : prédit vs observé")
        else:
            a.set_title("Discrimination dans le temps (modèle figé, entraîné mai-juil. 2008)")
        a.legend(fontsize=7)
        a.tick_params(axis="x", rotation=45)
    save(fig, "14_bank_real_drift.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    for j, metric in enumerate(("brier", "ece")):
        d = remed[remed.variant == "sans variables macro"]
        for r in d.remediation.unique():
            e = d[d.remediation == r]
            ax[j].plot(e.period, e[metric], "o-", ms=3, label=r)
        ax[j].set_title(f"{metric.upper() if metric == 'ece' else 'Brier'} par trimestre selon la remédiation (modèle sans macro)")
        ax[j].tick_params(axis="x", rotation=45)
    ax[0].legend(fontsize=7.5)
    save(fig, "15_bank_remediation.png")
    joblib.dump({k: v[0] for k, v in models.items()}, C.MODELS / "bank_models.joblib")
    # Référence trompeuse : validation croisée aléatoire (mélange des périodes) — ce qu'on aurait rapporté sans validation hors période
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    rand_cv = {}
    for vname, (num, cat) in variants.items():
        mdl = M.candidates(num, cat, ds.y.mean())["lightgbm"].set_params(model__n_estimators=300, model__learning_rate=0.03, model__min_child_samples=50)
        rand_cv[vname] = float(cross_val_score(mdl, ds.X[num + cat], ds.y, cv=StratifiedKFold(5, shuffle=True, random_state=C.SEED), scoring="roc_auc").mean())
        mdl_in = M.candidates(num, cat, ytr.mean())["lightgbm"].set_params(model__n_estimators=300, model__learning_rate=0.03, model__min_child_samples=50)
        rand_cv[vname + " (CV intra-période mai-juil. 2008)"] = float(cross_val_score(mdl_in, Xtr[num + cat], ytr, cv=StratifiedKFold(5, shuffle=True, random_state=C.SEED), scoring="roc_auc").mean())
    return {"random_split_cv_auc": rand_cv, "n": int(len(ds.y)), "train_period": "2008-05 → 2008-07", "valid_period": "2008-08",
            "train_rate": float(ytr.mean()), "valid_rate": float(yva.mean()), "quarters": bank.to_dict("records")}


# =====================================================================================
# main
# =====================================================================================
def main(fast=False):
    nt = 8 if fast else C.OPTUNA_TRIALS
    # ---------- Cas principal : UCI ----------
    uci = D.load_uci()
    RESULTS["data"] = {d.name: {"n": int(len(d.y)), "n_features": int(d.X.shape[1]), "pos_rate": float(d.y.mean()), **d.notes}
                       for d in (uci, D.load_german(), D.load_adult(), D.load_bank())}
    log("Phase 1 — UCI : construction et validation")
    res = build_and_validate(uci, nt, mlflow_on=True, cv_stability=not fast)
    figs_main(res)
    tr, va, te = res["idx"]
    RESULTS["uci"] = {"champion": res["champion"], "challenger": res["challenger"], "contenders": res["contenders"],
                      "calibration": res["cal_choice"], "threshold": res["thr"], "optuna": res["studies"],
                      "test": res["tdf"].set_index("model").to_dict("index"),
                      "valid": res["vdf"].set_index("model").to_dict("index")}

    log("Phase 2 — robustesse")
    key_cols = ["PAY_1", "LIMIT_BAL", "PAY_AMT1", "BILL_AMT1", "max_delay_6m"]
    rob = RB.run_all(res["score"], uci.X.loc[te], uci.y.loc[te], uci.num, res["thr"], key_cols, ["LIMIT_BAL", "AGE"])
    # correction du taux de base sur le scénario de changement de prévalence
    rng = np.random.default_rng(C.SEED)
    pa_rows = []
    pi_tr = float(uci.y.loc[tr].mean())
    for t in (0.10, 0.15, 0.30, 0.40, 0.50):
        Xs, ys = RB.prior_shift(uci.X.loc[te], uci.y.loc[te], t, rng)
        p = res["score"](Xs)
        pa = V.prior_shift_adjust(p, pi_tr, t)
        pa_rows.append({"target_rate": t, "ece_before": V.ece(ys.values, p), "ece_after": V.ece(ys.values, pa),
                        "brier_before": V.metrics(ys, p)["brier"], "brier_after": V.metrics(ys, pa)["brier"]})
    tab(rob, "uci_credit_robustness")
    tab(pd.DataFrame(pa_rows), "uci_prior_shift_correction")
    mono = [RB.monotonicity_check(res["score"], uci.X.loc[te], "PAY_1", [-2, -1, 0, 1, 2, 3, 4, 6, 8]),
            RB.monotonicity_check(res["score"], uci.X.loc[te], "LIMIT_BAL", [10000, 50000, 100000, 200000, 300000, 500000]),
            RB.monotonicity_check(res["score"], uci.X.loc[te], "AGE", [22, 30, 40, 50, 60, 70])]
    loc = EX.local_stability(res["score"], uci.X.loc[te], uci.num)
    RESULTS["uci"]["robustness"] = {"monotonicity": mono, "local_stability": loc, "prior_shift_correction": pa_rows}
    fig, ax = plt.subplots(2, 3, figsize=(14, 6.5))
    ref = rob[rob.test == "référence"].iloc[0]
    tests = [t for t in rob.test.unique() if t != "référence"]
    for a, t in zip(ax.ravel(), tests[:6]):
        d = rob[rob.test == t]
        a.plot(d.level, d.auc, "o-", label="AUC")
        a.axhline(ref.auc, color=PALETTE[0], ls=":", lw=1)
        a2 = a.twinx()
        a2.plot(d.level, d.ece, "s--", color=PALETTE[1], label="ECE")
        a2.plot(d.level, d.recall, "^-.", color=PALETTE[3], label="rappel")
        a2.set_ylim(0, 1)
        a.set_title(t, fontsize=9)
        a.set_ylabel("AUC")
        if t == tests[0]:
            h1, l1 = a.get_legend_handles_labels()
            h2, l2 = a2.get_legend_handles_labels()
            a.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower left")
    save(fig, "06_robustness.png")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for a, mm in zip(ax, mono):
        a.plot(mm["values"], mm["mean_pd"], "o-")
        a.set_title(f"{mm['col']} — PD moyenne (ICE)")
        a.set_xlabel(mm["col"])
    ax[0].set_ylabel("PD calibrée moyenne")
    save(fig, "07_monotonicity.png")

    log("Phase 3 — interprétabilité et équité")
    xgb = res["fitted"]["xgboost"] if res["champion"] not in ("xgboost", "lightgbm", "random_forest") else res["fitted"][res["champion"]]
    expl_model = res["champion"] if res["champion"] in ("xgboost", "lightgbm", "random_forest") else "xgboost"
    n_shap = 800 if expl_model == "random_forest" else 3000
    expl, Xs = EX.shap_values(xgb, uci.X.loc[te], n=n_shap)
    imp = EX.importance(expl)
    tab(imp.rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"}), "uci_shap_importance")
    import shap
    plt.figure(figsize=(8, 6))
    shap.summary_plot(expl.values, expl.data, feature_names=expl.feature_names, max_display=15, show=False)
    plt.title(f"SHAP — {expl_model} (test)")
    save(plt.gcf(), "08_shap_summary.png")
    # waterfall : un client à risque élevé et un client à faible risque
    sc = res["score"](Xs)
    for lab, i in (("risque_eleve", int(np.argmax(sc))), ("risque_faible", int(np.argmin(sc)))):
        plt.figure()
        shap.plots.waterfall(expl[i], max_display=10, show=False)
        plt.title(f"Client {lab.replace('_', ' ')} — PD calibrée {sc[i]:.1%}")
        save(plt.gcf(), f"10_shap_waterfall_{lab}.png")
    # PDP sur le modèle champion (pipeline brut)
    champ = res["fitted"][res["champion"]]
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
    pdp_rows = []
    for a, f in zip(ax, ["PAY_1", "LIMIT_BAL", "util_avg", "PAY_AMT1"]):
        pdres = partial_dependence(champ, uci.X.loc[te].sample(3000, random_state=C.SEED), [f], kind="both",
                                   grid_resolution=20, percentiles=(0.02, 0.98))
        grid = pdres["grid_values"][0]
        ice = pdres["individual"][0]
        for r in ice[:60]:
            a.plot(grid, r, color="grey", alpha=0.15, lw=0.6)
        a.plot(grid, pdres["average"][0], color=PALETTE[1], lw=2.2)
        a.set_title(f"PDP + ICE — {f}")
        pdp_rows += [{"feature": f, "value": float(g), "pd": float(v)} for g, v in zip(grid, pdres["average"][0])]
    ax[0].set_ylabel("PD brute du modèle")
    save(fig, "09_pdp_ice.png")
    tab(pd.DataFrame(pdp_rows), "uci_pdp")
    stab_df, stab = EX.shap_stability(xgb, uci.X.loc[tr], uci.y.loc[tr], uci.X.loc[te], n_boot=5)
    stab_df.reset_index().rename(columns={"index": "feature"}).to_csv(C.TAB / "uci_shap_stability.csv", index=False)
    RESULTS["uci"]["explainability"] = {"model": expl_model, "top10": imp.head(10).round(5).to_dict(), "shap_stability": stab}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    top = stab_df.mean(axis=1).nlargest(12).index[::-1]
    ax.boxplot([stab_df.loc[f].values for f in top], tick_labels=top, vert=False)
    ax.set(xlabel="|SHAP| moyen (5 ré-entraînements bootstrap)", title=f"Stabilité des explications — ρ Spearman moyen {stab['spearman_mean']:.3f}")
    save(fig, "11_shap_stability.png")

    fair, gaps = fairness_block(res, ["SEX", "AGE_BAND", "EDUCATION", "MARRIAGE"])
    RESULTS["uci"]["fairness"] = {"gaps": gaps.to_dict("records")}
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    for a, attr in zip(ax, ["SEX", "AGE_BAND", "EDUCATION", "MARRIAGE"]):
        d = fair[fair.attribute == attr]
        x = np.arange(len(d))
        w = 0.2
        for k, (col, lab) in enumerate((("flag_rate", "taux signalé"), ("tpr", "TPR"), ("fpr", "FPR"), ("base_rate", "taux de défaut"))):
            a.bar(x + (k - 1.5) * w, d[col], w, label=lab)
        a.set_xticks(x, d.group, rotation=20)
        a.set_title(attr)
    ax[0].legend(fontsize=7)
    save(fig, "12_fairness.png")

    # ---------- Portabilité : German Credit et Adult ----------
    log("Portabilité — German Credit et Adult")
    port = {}
    for ds, attrs in ((D.load_german(), ["SEX", "AGE_BAND", "FOREIGN"]), (D.load_adult(), ["SEX", "RACE", "AGE_BAND"])):
        r = build_and_validate(ds, max(8, nt // 2), cv_stability=False)
        f, g = fairness_block(r, attrs)
        te2 = r["idx"][2]
        rob2 = RB.run_all(r["score"], ds.X.loc[te2], ds.y.loc[te2], ds.num, r["thr"], ds.num[:4], ds.num[:1], reps=3)
        tab(rob2, f"{ds.name}_robustness")
        port[ds.name] = {"champion": r["champion"], "calibration": r["cal_choice"], "threshold": r["thr"],
                         "test": r["tdf"].set_index("model").to_dict("index"), "fairness_gaps": g.to_dict("records"),
                         "fairness_min_di": float(f.di_ratio_acceptance.min()),
                         "robust_auc_noise_0.5": float(rob2[(rob2.test.str.startswith("bruit")) & (rob2.level == 0.5)].auc.iloc[0])}
        RESULTS[ds.name] = port[ds.name]
        if ds.name == "adult":
            pass
    RESULTS["portability"] = port

    log("Phase 4 — simulation de dérive")
    sim, det = drift_simulation(res)
    RESULTS["drift_simulation"] = det
    log("Phase 4b — dérive réelle Bank Marketing")
    RESULTS["bank"] = bank_real_drift(nt)

    # ---------- Fiche de validation (feu tricolore) ----------
    log("Synthèse : fiche de validation")
    card = []
    for nm in ("uci_credit", "german_credit", "adult"):
        mt = pd.read_csv(C.TAB / f"{nm}_metrics_test.csv").iloc[-1]
        ci = pd.read_csv(C.TAB / f"{nm}_bootstrap_ci_test.csv").iloc[-1]
        calr = pd.read_csv(C.TAB / f"{nm}_calibration.csv")
        fg = pd.read_csv(C.TAB / f"{nm}_fairness_groups.csv")
        rb = pd.read_csv(C.TAB / f"{nm}_robustness.csv")
        noise = rb[(rb.test.str.startswith("bruit")) & (rb.level == 0.25)].auc.iloc[0]
        card.append({"dataset": nm, "model": mt.model, "auc": mt.auc, "auc_ci": f"[{ci.auc_lo:.3f} ; {ci.auc_hi:.3f}]",
                     "gini": mt.gini, "ks": mt.ks, "brier": mt.brier, "ece": mt.ece, "recall_at_thr": mt.recall,
                     "auc_drop_noise_0.25": mt.auc - noise, "min_di_ratio": fg.di_ratio_acceptance.min(),
                     "light_discrimination": "vert" if mt.gini > 0.4 else ("orange" if mt.gini > 0.25 else "rouge"),
                     "light_calibration": DR.light(mt.ece, C.ALERTS["ece"]),
                     "light_robustness": DR.light(mt.auc - noise, C.ALERTS["auc_drop"]),
                     "light_fairness": DR.light(fg.di_ratio_acceptance.min(), C.ALERTS["di_ratio"], higher_is_worse=False)})
    card = tab(pd.DataFrame(card), "validation_scorecard")
    RESULTS["scorecard"] = card.to_dict("records")

    fig, ax = plt.subplots(figsize=(9, 2.4))
    dims = ["light_discrimination", "light_calibration", "light_robustness", "light_fairness"]
    for i, r in card.iterrows():
        for j, d in enumerate(dims):
            ax.add_patch(plt.Rectangle((j, -i - 1), 0.95, 0.9, color=LIGHT[r[d]]))
            val = {"light_discrimination": f"Gini {r.gini:.2f}", "light_calibration": f"ECE {r.ece:.3f}",
                   "light_robustness": f"ΔAUC {r['auc_drop_noise_0.25']:.3f}", "light_fairness": f"DI min {r.min_di_ratio:.2f}"}[d]
            ax.text(j + 0.47, -i - 0.55, val, ha="center", va="center", fontsize=9, color="white", fontweight="bold")
    ax.set_xlim(0, 4)
    ax.set_ylim(-len(card), 0)
    ax.set_xticks(np.arange(4) + 0.47, ["Discrimination", "Calibration", "Robustesse (bruit 0,25σ)", "Équité (règle 4/5)"])
    ax.set_yticks(-np.arange(len(card)) - 0.55, card.dataset)
    ax.grid(False)
    ax.set_title("Fiche de validation — feu tricolore par dimension (test)")
    save(fig, "16_validation_scorecard.png")

    # Artefacts pour le dashboard / la surveillance
    joblib.dump({"model": res["fitted"][res["champion"]], "champion": res["champion"], "calibrator": res["calib"],
                 "calibration": res["cal_choice"], "threshold": res["thr"], "num": uci.num, "cat": uci.cat,
                 "reference_X": uci.X.loc[va], "reference_scores": res["score"](uci.X.loc[va]),
                 "reference_y": uci.y.loc[va].values}, C.MODELS / "uci_champion.joblib", compress=3)
    RESULTS["runtime_s"] = round(time.time() - T0, 1)
    (C.REPORTS / "results.json").write_text(json.dumps(jsonable(RESULTS), indent=2, ensure_ascii=False, default=str))
    log("Terminé.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(ap.parse_args().fast)
