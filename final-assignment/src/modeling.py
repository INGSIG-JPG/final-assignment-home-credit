"""Modelos, validación cruzada y métricas de evaluación."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config as cfg


# ------------------------------------------------------------------- modelos
def make_dummy() -> DummyClassifier:
    """Referencia trivial: predice la tasa base para todos (AUC = 0.5)."""
    return DummyClassifier(strategy="prior")


def make_baseline(cat: list[str], num: list[str]) -> Pipeline:
    """Baseline interpretable: Regresión Logística (estándar histórico del scoring)."""
    pre = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=False)),
                              ("sc", StandardScaler())]), num),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                              ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                   min_frequency=0.01))]), cat),
        ]
    )
    clf = LogisticRegression(C=0.1, max_iter=2000, random_state=cfg.SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def make_main(cat: list[str], num: list[str]) -> Pipeline:
    """Modelo principal: Gradient Boosting sobre histogramas (HistGradientBoosting).

    Maneja nulos de forma nativa, captura relaciones no lineales e interacciones y es el
    tipo de modelo que domina en datos tabulares de riesgo de crédito.
    """
    pre = ColumnTransformer(
        [
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                   encoded_missing_value=np.nan, dtype=float), cat),
            ("num", "passthrough", num),
        ]
    )
    mask = [True] * len(cat) + [False] * len(num)
    clf = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=100,
        l2_regularization=1.0, categorical_features=mask if cat else None,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
        random_state=cfg.SEED,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


# ------------------------------------------------------------------ validación
def cross_validate_oof(make_model, X: pd.DataFrame, y: pd.Series, n_splits: int | None = None):
    """Validación cruzada estratificada. Devuelve AUC por pliegue y predicciones fuera de pliegue (OOF).

    Las predicciones OOF son 'honestas' (cada registro se predice con un modelo que no lo vio)
    y se usan para elegir el umbral de decisión SIN tocar el conjunto de prueba.
    """
    n_splits = n_splits or cfg.CV_FOLDS
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg.SEED)
    oof = np.zeros(len(y))
    aucs = []
    for tr, va in skf.split(X, y):
        model = make_model()
        model.fit(X.iloc[tr], y.iloc[tr])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        aucs.append(roc_auc_score(y.iloc[va], oof[va]))
    return np.array(aucs), oof


# -------------------------------------------------------------------- métricas
def ks_statistic(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def evaluate(y, p) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "ks": ks_statistic(y, p),
        "brier": float(brier_score_loss(y, p)),
        "base_rate": float(np.mean(y)),
    }


def gains_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Tabla por decil de riesgo (decil 1 = 10 % de solicitantes con mayor riesgo predicho)."""
    y = np.asarray(y)
    order = np.argsort(-np.asarray(p))
    chunks = np.array_split(order, n_bins)
    rows, cum_def, cum_n = [], 0, 0
    total_def, base = y.sum(), y.mean()
    for i, idx in enumerate(chunks, start=1):
        d, n = int(y[idx].sum()), len(idx)
        cum_def += d
        cum_n += n
        rows.append({
            "decil_riesgo": i,
            "solicitantes": n,
            "impagos": d,
            "tasa_impago_%": 100 * d / n,
            "captura_acumulada_%": 100 * cum_def / total_def,
            "lift_acumulado": (cum_def / cum_n) / base,
        })
    return pd.DataFrame(rows)


def top_fraction_metrics(y, p, frac: float) -> dict:
    """Matriz de confusión si se marca como 'alto riesgo' al `frac` más riesgoso."""
    y = np.asarray(y)
    k = int(round(len(y) * frac))
    flagged = np.zeros(len(y), dtype=bool)
    flagged[np.argsort(-np.asarray(p))[:k]] = True
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum())
    tn = int((~flagged & (y == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "fraction": frac, "n_flagged": k, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "lift": precision / max(np.mean(y), 1e-12),
        "accuracy": (tp + tn) / len(y),
    }


# ------------------------------------------------------------- interpretación
def permutation_importance_raw(model, X: pd.DataFrame, y, n_sample: int = 20000,
                               n_repeats: int = 3) -> pd.DataFrame:
    """Importancia por permutación a nivel de variable original (caída de AUC al barajarla)."""
    rng = np.random.RandomState(cfg.SEED)
    idx = rng.choice(len(X), size=min(n_sample, len(X)), replace=False)
    Xs, ys = X.iloc[idx].reset_index(drop=True), np.asarray(y)[idx]
    base = roc_auc_score(ys, model.predict_proba(Xs)[:, 1])
    rows = []
    for col in X.columns:
        drops = []
        for r in range(n_repeats):
            Xp = Xs.copy()
            Xp[col] = rng.permutation(Xp[col].values)
            drops.append(base - roc_auc_score(ys, model.predict_proba(Xp)[:, 1]))
        rows.append((col, float(np.mean(drops)), float(np.std(drops))))
    out = pd.DataFrame(rows, columns=["variable", "caida_auc", "desv"])
    return out.sort_values("caida_auc", ascending=False).reset_index(drop=True)
