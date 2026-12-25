"""Rebuild churn/model.joblib from the data:  python train.py"""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score, precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from churn.core import FEATURES, THRESHOLD, make_model, prepare

raw = pd.read_csv("data/telco.csv")
clean, _ = prepare(raw)
y = (clean.Churn == "Yes").astype(int)
train, test = train_test_split(clean, test_size=0.2, stratify=y, random_state=42)
model = make_model(C=0.03).fit(train[FEATURES], y.loc[train.index])
p = model.predict_proba(test[FEATURES])[:, 1]
truth = y.loc[test.index]
metrics = {"recall": recall_score(truth, p >= THRESHOLD),
           "precision": precision_score(truth, p >= THRESHOLD),
           "roc_auc": roc_auc_score(truth, p)}
baseline = np.asarray(model.named_steps["prep"].transform(train[FEATURES]).mean(axis=0)).ravel()
joblib.dump({"model": model, "baseline": baseline, "threshold": THRESHOLD, "metrics": metrics},
            "churn/model.joblib")
print(metrics)
