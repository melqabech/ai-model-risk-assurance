"""Dashboard Model Risk — streamlit run dashboard/app.py

Lit les artefacts produits par run_pipeline.py (reports/tables, reports/results.json, models/uci_champion.joblib).
L'onglet « Surveillance d'un lot » permet de charger un CSV de nouveaux dossiers (mêmes colonnes que le jeu UCI
préparé) et calcule PSI, CSI, PD moyenne et alertes ; si une colonne `default` est fournie, AUC / ECE / rappel aussi.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src import drift as DR  # noqa: E402
from src import validation as V  # noqa: E402

T = ROOT / "reports" / "tables"
FIG = ROOT / "reports" / "figures"
st.set_page_config(page_title="Model Risk & Assurance", layout="wide")
R = json.loads((ROOT / "reports" / "results.json").read_text())
COL = {"vert": "#81b29a", "orange": "#f2a65a", "rouge": "#d1495b"}


def tab(n):
    return pd.read_csv(T / f"{n}.csv")


def badge(label, light, value):
    st.markdown(f"<div style='background:{COL[light]};color:white;padding:10px;border-radius:8px;text-align:center'>"
                f"<b>{label}</b><br><span style='font-size:1.4em'>{value}</span></div>", unsafe_allow_html=True)


st.title("AI Model Risk & Assurance — tableau de bord de validation et de surveillance")
u = R["uci"]
st.caption(f"Modèle champion : **{u['champion']}** calibré ({u['calibration']}), seuil de décision {u['threshold']:.3f} "
           f"(coût FN:FP = {C.COST_FN:.0f}:{C.COST_FP:.0f}, hypothèse). Challenger interprétable : {u['challenger']}.")

tabs = st.tabs(["Synthèse", "Performance", "Calibration", "Robustesse", "Explicabilité", "Équité", "Dérive simulée", "Dérive réelle (Bank Marketing)", "Surveillance d'un lot"])

with tabs[0]:
    card = tab("validation_scorecard")
    for _, r in card.iterrows():
        st.subheader(r.dataset)
        c = st.columns(4)
        with c[0]:
            badge("Discrimination", r.light_discrimination, f"Gini {r.gini:.2f}")
        with c[1]:
            badge("Calibration", r.light_calibration, f"ECE {r.ece:.3f}")
        with c[2]:
            badge("Robustesse", r.light_robustness, f"ΔAUC {r['auc_drop_noise_0.25']:.3f}")
        with c[3]:
            badge("Équité (4/5)", r.light_fairness, f"DI min {r.min_di_ratio:.2f}")
    sim = tab("drift_simulation_batches")
    last = sim.iloc[-1]
    st.subheader("Dernier lot surveillé (simulation)")
    c = st.columns(4)
    with c[0]:
        badge("PSI du score", last.light_psi, f"{last.score_psi:.3f}")
    with c[1]:
        badge("AUC", last.light_auc, f"{last.auc:.3f}")
    with c[2]:
        badge("ECE", last.light_ece, f"{last.ece:.3f}")
    with c[3]:
        badge("Rappel", last.light_recall, f"{last.recall:.2f}")

with tabs[1]:
    m = tab("uci_credit_metrics_test")
    st.dataframe(m.round(4), use_container_width=True)
    st.plotly_chart(px.bar(m, x="model", y=["auc", "pr_auc", "gini"], barmode="group", title="Discrimination (test)"), use_container_width=True)
    ci = tab("uci_credit_bootstrap_ci_test")
    st.write("Intervalles de confiance bootstrap (95 %)")
    st.dataframe(ci.round(4), use_container_width=True)
    st.write("Tests de DeLong (champion vs autres)")
    st.dataframe(tab("uci_credit_delong_vs_champion").round(4), use_container_width=True)
    cs = tab("uci_credit_cv_stability") if (T / "uci_credit_cv_stability.csv").exists() else None
    if cs is not None:
        st.plotly_chart(px.box(cs, x="model", y="auc", title="AUC en validation croisée 5×2"), use_container_width=True)

with tabs[2]:
    st.dataframe(tab("uci_credit_calibration").round(4), use_container_width=True)
    st.image(str(FIG / "03_calibration.png"))
    cc = tab("uci_credit_threshold_cost_curve")
    st.plotly_chart(px.line(cc, x="threshold", y="cost_per_client", title="Coût attendu par client selon le seuil (validation)"), use_container_width=True)

with tabs[3]:
    rb = tab("uci_credit_robustness")
    test = st.selectbox("Perturbation", [t for t in rb.test.unique() if t != "référence"])
    d = rb[rb.test == test]
    st.plotly_chart(px.line(d, x="level", y=["auc", "ece", "recall", "brier"], markers=True, title=test), use_container_width=True)
    st.json(R["uci"]["robustness"]["monotonicity"])
    st.dataframe(tab("uci_prior_shift_correction").round(4))

with tabs[4]:
    imp = tab("uci_shap_importance").head(20)
    st.plotly_chart(px.bar(imp[::-1], x="mean_abs_shap", y="feature", orientation="h", title="Importance SHAP"), use_container_width=True)
    st.write("Stabilité des explications :", R["uci"]["explainability"]["shap_stability"])
    st.image(str(FIG / "09_pdp_ice.png"))
    c = st.columns(2)
    c[0].image(str(FIG / "10_shap_waterfall_risque_eleve.png"))
    c[1].image(str(FIG / "10_shap_waterfall_risque_faible.png"))

with tabs[5]:
    ds = st.selectbox("Jeu de données", ["uci_credit", "german_credit", "adult"])
    f = tab(f"{ds}_fairness_groups")
    attr = st.selectbox("Attribut", f.attribute.unique())
    d = f[f.attribute == attr]
    st.plotly_chart(px.bar(d, x="group", y=["flag_rate", "tpr", "fpr", "base_rate", "mean_pd"], barmode="group"), use_container_width=True)
    st.dataframe(d.round(4), use_container_width=True)
    st.dataframe(tab(f"{ds}_fairness_gaps_ci").round(4), use_container_width=True)
    st.info("Un écart entre groupes est un signal à analyser (taux de base différents, variables proxy, besoin métier), pas une preuve de discrimination.")

with tabs[6]:
    sim = tab("drift_simulation_batches")
    metric = st.selectbox("Indicateur", ["score_psi", "max_feature_psi", "domain_auc", "auc", "ece", "brier", "recall", "calib_gap"])
    fig = px.line(sim, x="batch", y=metric, color="phase", markers=True)
    if metric in ("score_psi", "max_feature_psi"):
        fig.add_hline(C.ALERTS["psi"][0], line_dash="dash", line_color="orange")
        fig.add_hline(C.ALERTS["psi"][1], line_dash="dash", line_color="red")
    st.plotly_chart(fig, use_container_width=True)
    st.json(R["drift_simulation"])
    st.dataframe(sim.round(4), use_container_width=True)

with tabs[7]:
    b = tab("bank_drift_by_quarter")
    st.plotly_chart(px.line(b, x="period", y=["auc", "obs_rate", "mean_pred"], color="variant", markers=True), use_container_width=True)
    st.dataframe(b.round(4), use_container_width=True)
    rem = tab("bank_remediation")
    st.plotly_chart(px.line(rem[rem.variant == "sans variables macro"], x="period", y="brier", color="remediation", markers=True, title="Remédiations"), use_container_width=True)

with tabs[8]:
    st.write("Chargez un lot de dossiers (CSV, colonnes du jeu UCI préparé ; colonne `default` optionnelle).")
    art = joblib.load(ROOT / "models" / "uci_champion.joblib")
    up = st.file_uploader("Lot CSV", type="csv")
    if up is not None:
        Xb = pd.read_csv(up)
        cols = art["num"] + art["cat"]
        raw = art["model"].predict_proba(Xb[cols])[:, 1]
        p = raw if art["calibrator"] is None else art["calibrator"].transform(raw)
        psi = DR.psi_num(art["reference_scores"], p)
        fd = DR.feature_drift(art["reference_X"], Xb[cols], art["num"], art["cat"])
        c = st.columns(3)
        with c[0]:
            badge("PSI du score", DR.light(psi, C.ALERTS["psi"]), f"{psi:.3f}")
        with c[1]:
            badge("PSI max variables", DR.light(fd.psi.max(), C.ALERTS["psi"]), f"{fd.psi.max():.3f}")
        c[2].metric("PD moyenne", f"{p.mean():.1%}", f"{p.mean() - art['reference_scores'].mean():+.1%} vs référence")
        if "default" in Xb:
            mt = V.metrics(Xb["default"], p, art["threshold"])
            st.write({k: round(v, 4) for k, v in mt.items()})
        st.dataframe(fd.round(4), use_container_width=True)
