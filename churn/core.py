"""Shared logic for training, the notebook and the application."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure", "MonthlyCharges"]
CATEGORICAL = ["Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
               "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
               "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
FEATURES = NUMERIC + CATEGORICAL
AUDIT_ONLY = ["gender", "SeniorCitizen"]   # never given to the model

# Business assumptions (AED). NovaTel should replace them with real figures.
OFFER_COST, CUSTOMER_VALUE, OFFER_SUCCESS = 50.0, 600.0, 0.30
THRESHOLD = OFFER_COST / (OFFER_SUCCESS * CUSTOMER_VALUE)   # break-even probability

FRIENDLY = {"tenure": "Length of time as a customer", "MonthlyCharges": "Monthly charge",
            "Contract": "Contract type", "InternetService": "Internet service",
            "PaymentMethod": "Payment method", "PaperlessBilling": "Paperless billing",
            "OnlineSecurity": "Online security add-on", "TechSupport": "Tech support add-on",
            "OnlineBackup": "Online backup add-on", "DeviceProtection": "Device protection add-on",
            "StreamingTV": "TV streaming", "StreamingMovies": "Film streaming",
            "MultipleLines": "Multiple lines", "PhoneService": "Phone service",
            "Partner": "Has a partner", "Dependents": "Has dependants"}


def prepare(raw: pd.DataFrame):
    """Validate and tidy records. Returns (clean, problems).

    Rows with impossible values are left out of `clean` and listed in `problems`."""
    missing = [c for c in FEATURES if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if raw.empty:
        raise ValueError("The file has no customer rows")
    df = raw.copy()
    for column in NUMERIC:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in CATEGORICAL:
        df[column] = df[column].astype("string").str.strip()
        df[column] = df[column].replace({"No internet service": "No", "No phone service": "No"})
    problems = pd.Series("", index=df.index, dtype="object")
    bad_tenure = ~df["tenure"].between(0, 120)
    bad_charge = ~df["MonthlyCharges"].between(0, 1000)
    blank = df[CATEGORICAL].isna().any(axis=1) | df[CATEGORICAL].eq("").any(axis=1).fillna(False)
    problems[blank] += "blank category; "
    problems[bad_tenure] += "tenure must be 0-120 months; "
    problems[bad_charge] += "monthly charge must be 0-1000; "
    good = problems.eq("")
    report = df.loc[~good].assign(problem=problems[~good])
    clean = df.loc[good].copy()
    clean[CATEGORICAL] = clean[CATEGORICAL].astype(object)
    return clean, report


def make_model(C: float = 1.0) -> Pipeline:
    """Preprocessing and logistic regression in one object, so they cannot drift apart."""
    encode = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CATEGORICAL)])
    return Pipeline([("prep", encode), ("clf", LogisticRegression(C=C, max_iter=5000))])


def unseen_values(model: Pipeline, clean: pd.DataFrame) -> dict:
    """Categories in the new data that the model never saw in training."""
    encoder = model.named_steps["prep"].named_transformers_["cat"]
    found = {}
    for column, known in zip(CATEGORICAL, encoder.categories_):
        new = sorted(set(clean[column]) - set(known))
        if new:
            found[column] = new
    return found


def contributions(model: Pipeline, clean: pd.DataFrame, baseline: np.ndarray) -> pd.DataFrame:
    """Each original feature's push on the log-odds, relative to the average customer."""
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    matrix = prep.transform(clean[FEATURES])
    matrix = matrix.toarray() if hasattr(matrix, "toarray") else matrix
    pushed = (matrix - baseline) * clf.coef_[0]
    names = prep.get_feature_names_out()
    owner = [next(f for f in FEATURES if n.split("__")[1] == f or n.split("__")[1].startswith(f + "_"))
             for n in names]
    return pd.DataFrame(pushed, columns=owner, index=clean.index).T.groupby(level=0).sum().T


def score(bundle: dict, raw: pd.DataFrame):
    """Return (ranked customers with risk, action and reasons; rejected rows)."""
    clean, report = prepare(raw)
    if clean.empty:
        return clean, report
    model = bundle["model"]
    probability = model.predict_proba(clean[FEATURES])[:, 1]
    pushes = contributions(model, clean, bundle["baseline"])
    reasons = []
    for _, row in pushes.iterrows():
        top = row[row > 0.1].sort_values(ascending=False).head(3)
        reasons.append("; ".join(FRIENDLY[f] for f in top.index) or "No strong risk factor")
    out = clean.copy()
    out["churn_risk"] = probability
    out["action"] = np.select([probability >= 0.6, probability >= bundle["threshold"]],
                              ["Call and offer", "Send offer"], "No offer")
    out["main_reasons"] = reasons
    return out.sort_values("churn_risk", ascending=False), report
