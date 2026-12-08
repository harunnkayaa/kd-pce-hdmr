"""Dataset loading and splitting."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

DATASETS = {
    # FICO HELOC (Explainable ML Challenge): 23 numeric features, target 1 = "Bad" risk
    "fico": dict(file="fico.csv", target="RiskPerformance"),
    # Diabetes 130-US hospitals (Strack et al. 2014): readmission, one-hot encoded
    "readmission": dict(file="readmission.csv", target="readmitted"),
}


def load(name):
    cfg = DATASETS[name]
    df = pd.read_csv(DATA_DIR / cfg["file"])
    y = df[cfg["target"]].astype(int).to_numpy()
    X = df.drop(columns=[cfg["target"]])
    # drop constant columns (a few one-hot levels never occur)
    X = X.loc[:, X.nunique() > 1]
    # xgboost does not accept '[', ']' or '<' in feature names (age bins, lab ranges)
    X.columns = [c.replace("[", "").replace(")", "").replace("]", "").replace("<", "lt").replace(">", "gt")
                 for c in X.columns]
    return X.astype(float), y


def split(X, y, seed=0, test_size=0.2, val_size=0.2, max_train=None):
    """Stratified train / val / test split. max_train caps the training (= distillation) set."""
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    rel_val = val_size / (1 - test_size)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=rel_val, stratify=y_tmp, random_state=seed)
    if max_train is not None and len(X_tr) > max_train:
        X_tr, _, y_tr, _ = train_test_split(X_tr, y_tr, train_size=max_train, stratify=y_tr, random_state=seed)
    return (X_tr, y_tr), (X_va, y_va), (X_te, y_te)
