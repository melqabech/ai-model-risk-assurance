"""Chargement et préparation des 4 jeux de données.

* UCI Default of Credit Card Clients : cas principal (risque de crédit).
* German Credit et Adult : portabilité du cadre de validation et équité.
* Bank Marketing (bank-additional-full) : seul jeu ordonné dans le temps (mai 2008 -> nov. 2010),
  utilisé pour une surveillance de dérive *réelle* hors période.
Les attributs sensibles sont renvoyés à part et ne servent qu'à l'audit d'équité.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: pd.Series
    num: list
    cat: list
    sensitive: pd.DataFrame
    period: pd.Series | None = None
    notes: dict = field(default_factory=dict)


def _age_band(a):
    return pd.cut(a, [0, 29, 45, 200], labels=["<30", "30-45", ">45"]).astype(str)


def load_uci() -> Dataset:
    df = pd.read_excel(C.RAW / "uci_credit_default.xls", header=1).set_index("ID")
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": "default"})
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    pay = [f"PAY_{i}" for i in range(1, 7)]
    bill = [f"BILL_AMT{i}" for i in range(1, 7)]
    pamt = [f"PAY_AMT{i}" for i in range(1, 7)]
    X = df[["LIMIT_BAL", "AGE", "EDUCATION", "MARRIAGE"] + pay + bill + pamt].copy()
    lim = df["LIMIT_BAL"].clip(lower=1)
    X["util_1"] = df["BILL_AMT1"] / lim
    X["util_avg"] = df[bill].mean(axis=1) / lim
    X["delay_count_6m"] = (df[pay] > 0).sum(axis=1)
    X["max_delay_6m"] = df[pay].clip(lower=0).max(axis=1)
    X["pay_ratio_1"] = (df["PAY_AMT1"] / df["BILL_AMT2"].where(df["BILL_AMT2"] > 0)).clip(0, 5).fillna(1.0)
    X["EDUCATION"] = X["EDUCATION"].map({1: "graduate", 2: "university", 3: "high_school", 4: "other"})
    X["MARRIAGE"] = X["MARRIAGE"].map({1: "married", 2: "single", 3: "other"})
    sens = pd.DataFrame({
        "SEX": df["SEX"].map({1: "homme", 2: "femme"}),
        "AGE_BAND": _age_band(df["AGE"]),
        "EDUCATION": X["EDUCATION"],
        "MARRIAGE": X["MARRIAGE"],
    }, index=df.index)
    cat = ["EDUCATION", "MARRIAGE"]
    num = [c for c in X.columns if c not in cat]
    X[num] = X[num].astype(float)
    return Dataset("uci_credit", X, df["default"].astype(int), num, cat, sens,
                   notes={"target": "défaut de paiement le mois suivant", "excluded": ["SEX"]})


GERMAN_COLS = ["status", "duration", "credit_history", "purpose", "amount", "savings", "employment",
               "installment_rate", "personal_status_sex", "other_debtors", "residence_since", "property", "age",
               "other_installment", "housing", "existing_credits", "job", "people_liable", "telephone",
               "foreign_worker", "target"]


def load_german() -> Dataset:
    df = pd.read_csv(C.RAW / "german_credit.csv", header=None, names=GERMAN_COLS)
    y = (df["target"] == 2).astype(int)  # 2 = mauvais payeur
    sex = df["personal_status_sex"].map({"A91": "homme", "A92": "femme", "A93": "homme", "A94": "homme", "A95": "femme"})
    X = df.drop(columns=["target", "personal_status_sex"])
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    sens = pd.DataFrame({"SEX": sex, "AGE_BAND": _age_band(df["age"]), "FOREIGN": df["foreign_worker"].map({"A201": "oui", "A202": "non"})})
    return Dataset("german_credit", X, y, num, cat, sens,
                   notes={"target": "mauvais payeur (classe 2)", "excluded": ["personal_status_sex"]})


ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation",
              "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"]


def load_adult() -> Dataset:
    df = pd.read_csv(C.RAW / "adult.csv", header=None, names=ADULT_COLS, na_values="?", skipinitialspace=True)
    y = df["income"].str.contains(">50K").astype(int)
    X = df.drop(columns=["income", "sex", "race", "fnlwgt", "education"])
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    sens = pd.DataFrame({"SEX": df["sex"].map({"Male": "homme", "Female": "femme"}),
                         "RACE": np.where(df["race"] == "White", "white", "non_white"),
                         "AGE_BAND": _age_band(df["age"])})
    return Dataset("adult", X, y, num, cat, sens,
                   notes={"target": "revenu > 50 k$", "excluded": ["sex", "race", "fnlwgt", "education (doublon)"]})


MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def load_bank() -> Dataset:
    """Fichier dans l'ordre chronologique (mai 2008 -> novembre 2010, cf. Moro et al., 2014).
    L'année n'est pas fournie : on l'infère quand la séquence des mois recule. `duration` est
    exclue (connue seulement après l'appel : fuite de cible)."""
    df = pd.read_csv(C.RAW / "bank_additional_full.csv", sep=";")
    m = df["month"].map({k: i + 1 for i, k in enumerate(MONTHS)})
    year = 2008 + (m.diff().fillna(0) < 0).cumsum()
    period = pd.PeriodIndex.from_fields(year=year, month=m, freq="M").astype(str)
    y = (df["y"] == "yes").astype(int)
    X = df.drop(columns=["y", "duration", "month", "day_of_week"])
    X.columns = [c.replace(".", "_") for c in X.columns]
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    sens = pd.DataFrame({"AGE_BAND": _age_band(df["age"]), "MARITAL": df["marital"]})
    return Dataset("bank_marketing", X, y, num, cat, sens, period=pd.Series(period, index=df.index, name="period"),
                   notes={"target": "souscription d'un dépôt à terme", "excluded": ["duration (fuite)", "month", "day_of_week"]})


def split(ds: Dataset, seed=C.SEED):
    """60 % entraînement / 20 % validation (sélection, calibration, seuil) / 20 % test (évaluation finale)."""
    idx = ds.X.index
    tr, te = train_test_split(idx, test_size=0.2, stratify=ds.y, random_state=seed)
    tr, va = train_test_split(tr, test_size=0.25, stratify=ds.y.loc[tr], random_state=seed)
    return tr, va, te
