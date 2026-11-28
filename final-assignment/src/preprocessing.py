"""Carga, auditoría de calidad, limpieza e ingeniería de variables."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as cfg

DAYS_EMPLOYED_ANOMALY = 365243  # valor centinela conocido en application_train.csv


# --------------------------------------------------------------------------- carga
def load_application(path: str | Path | None = None, nrows: int | None = None) -> pd.DataFrame:
    """Lee application_train.csv (ruta relativa a data/raw por defecto)."""
    path = Path(path) if path else cfg.DATA_DIR / "application_train.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró {path}.\n"
            "Descarga application_train.csv de la competición 'Home Credit Default Risk' "
            "(ver data/README.md) y colócalo en data/raw/."
        )
    return pd.read_csv(path, nrows=nrows)


# ------------------------------------------------------------------ comprensión
def understand(df: pd.DataFrame) -> dict:
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    num_cols = df.select_dtypes(include="number").columns.tolist()
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_numeric": len(num_cols),
        "n_categorical": len(cat_cols),
        "n_unique_ids": int(df[cfg.ID_COL].nunique()) if cfg.ID_COL in df else None,
        "target_rate": float(df[cfg.TARGET].mean()),
        "n_defaults": int(df[cfg.TARGET].sum()),
    }


def dtype_table(df: pd.DataFrame) -> pd.DataFrame:
    """Diccionario básico: tipo, nulos y n.º de valores únicos por variable."""
    return pd.DataFrame(
        {
            "tipo": df.dtypes.astype(str),
            "pct_nulos": (df.isna().mean() * 100).round(2),
            "n_unicos": df.nunique(),
        }
    ).sort_values("pct_nulos", ascending=False)


# --------------------------------------------------------------------- calidad
def quality_report(df: pd.DataFrame) -> dict:
    """Valores nulos, duplicados, valores imposibles/extremos y categorías raras."""
    out: dict = {}
    miss = (df.isna().mean() * 100).sort_values(ascending=False)
    out["missing_top"] = miss[miss > 0].round(2)
    out["n_cols_with_nulls"] = int((miss > 0).sum())
    out["n_cols_over_50pct_nulls"] = int((miss > 50).sum())
    out["duplicated_rows"] = int(df.duplicated().sum())
    out["duplicated_ids"] = int(df[cfg.ID_COL].duplicated().sum()) if cfg.ID_COL in df else 0

    anomalies = []
    if "DAYS_EMPLOYED" in df:
        n = int((df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_ANOMALY).sum())
        anomalies.append(("DAYS_EMPLOYED = 365243 (valor centinela, ~1000 años)", n))
    if "DAYS_BIRTH" in df:
        anomalies.append(("DAYS_BIRTH >= 0 (edad imposible)", int((df["DAYS_BIRTH"] >= 0).sum())))
    for col in ("CODE_GENDER", "ORGANIZATION_TYPE"):
        if col in df:
            anomalies.append((f"{col} = 'XNA' (categoría no informada)", int((df[col] == "XNA").sum())))
    for col in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"):
        if col in df:
            anomalies.append((f"{col} <= 0", int((df[col] <= 0).sum())))
    if "AMT_INCOME_TOTAL" in df:
        p999 = df["AMT_INCOME_TOTAL"].quantile(0.999)
        anomalies.append((f"AMT_INCOME_TOTAL > percentil 99.9 ({p999:,.0f})", int((df["AMT_INCOME_TOTAL"] > p999).sum())))
    out["anomalies"] = pd.DataFrame(anomalies, columns=["problema", "n_registros"])

    rare = []
    for col in df.select_dtypes(exclude="number").columns:
        freq = df[col].value_counts(normalize=True)
        n_rare = int((freq < 0.01).sum())
        if n_rare:
            rare.append((col, n_rare, int(len(freq))))
    out["rare_categories"] = pd.DataFrame(rare, columns=["variable", "n_categorias_<1%", "n_categorias"])
    return out


# -------------------------------------------------------------------- limpieza
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Corrige anomalías sin usar información del objetivo (no hay fuga)."""
    d = df.copy()
    if cfg.ID_COL in d:
        d = d.drop_duplicates(subset=cfg.ID_COL)
    if "DAYS_EMPLOYED" in d:
        mask = d["DAYS_EMPLOYED"] == DAYS_EMPLOYED_ANOMALY
        d["DAYS_EMPLOYED_ANOM"] = mask.astype(int)  # la anomalía puede ser informativa -> bandera
        d.loc[mask, "DAYS_EMPLOYED"] = np.nan
    for col in ("CODE_GENDER", "ORGANIZATION_TYPE"):
        if col in d:
            d[col] = d[col].replace("XNA", np.nan)
    return d


# ----------------------------------------------------------------- features
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Variables de negocio interpretables (ratios de capacidad de pago, edad, etc.)."""
    d = df.copy()

    def ratio(a, b):
        return d[a] / d[b].replace(0, np.nan)

    if "DAYS_BIRTH" in d:
        d["AGE_YEARS"] = -d["DAYS_BIRTH"] / 365.25
    if "DAYS_EMPLOYED" in d:
        d["YEARS_EMPLOYED"] = -d["DAYS_EMPLOYED"] / 365.25
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"} <= set(d):
        d["CREDIT_INCOME_RATIO"] = ratio("AMT_CREDIT", "AMT_INCOME_TOTAL")
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"} <= set(d):
        d["ANNUITY_INCOME_RATIO"] = ratio("AMT_ANNUITY", "AMT_INCOME_TOTAL")
    if {"AMT_CREDIT", "AMT_ANNUITY"} <= set(d):
        d["CREDIT_TERM_MONTHS"] = ratio("AMT_CREDIT", "AMT_ANNUITY")
    if {"AMT_GOODS_PRICE", "AMT_CREDIT"} <= set(d):
        d["GOODS_CREDIT_RATIO"] = ratio("AMT_GOODS_PRICE", "AMT_CREDIT")
    if {"DAYS_EMPLOYED", "DAYS_BIRTH"} <= set(d):
        d["EMPLOYED_AGE_RATIO"] = ratio("DAYS_EMPLOYED", "DAYS_BIRTH")
    ext = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in d]
    if ext:
        d["EXT_SOURCE_MEAN"] = d[ext].mean(axis=1)
        d["EXT_SOURCE_MIN"] = d[ext].min(axis=1)
        d["EXT_SOURCE_N_MISSING"] = d[ext].isna().sum(axis=1)
    doc_cols = [c for c in d if c.startswith("FLAG_DOCUMENT_")]
    if doc_cols:
        d["N_DOCUMENTS"] = d[doc_cols].sum(axis=1)
    return d


def feature_lists(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    feats = [c for c in df.columns if c not in cfg.EXCLUDED_FEATURES]
    cat = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
    num = [c for c in feats if c not in cat]
    return cat, num


# -------------------------------------------------------------------- split
def split_data(df: pd.DataFrame):
    """Partición estratificada 80/20 con semilla fija.

    El conjunto de prueba se aparta ANTES de ajustar cualquier imputador, escalador o
    modelo, para evitar fuga de información. Todo el preprocesamiento vive dentro de
    un Pipeline que se ajusta sólo con entrenamiento.
    """
    cat, num = feature_lists(df)
    X = df[cat + num]
    y = df[cfg.TARGET].astype(int)
    return train_test_split(X, y, test_size=cfg.TEST_SIZE, stratify=y, random_state=cfg.SEED)
