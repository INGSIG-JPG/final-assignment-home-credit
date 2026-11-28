"""Genera un CSV SINTÉTICO con el mismo esquema parcial que application_train.csv.

SOLO sirve para probar que el código corre de punta a punta. Sus cifras NO son reales y
NUNCA deben usarse en la presentación. Uso:
    python tools/make_synthetic_data.py ruta/salida/application_train.csv [n_filas]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def make(n: int = 40000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    ext = rng.beta(5, 3, size=(n, 3))
    income = np.exp(rng.normal(11.9, 0.55, n))
    credit = income * rng.uniform(1, 6, n)
    annuity = credit / rng.uniform(10, 40, n)
    age_years = rng.uniform(21, 68, n)
    emp_years = np.clip(rng.exponential(6, n), 0, age_years - 18)
    edu = rng.choice(["Secondary / secondary special", "Higher education", "Incomplete higher", "Lower secondary"],
                     n, p=[0.7, 0.22, 0.05, 0.03])
    inc_type = rng.choice(["Working", "Commercial associate", "Pensioner", "State servant", "Unemployed"],
                          n, p=[0.5, 0.23, 0.18, 0.07, 0.02])
    contract = rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1])
    logit = (-2.4 - 3.2 * (ext.mean(axis=1) - 0.62) + 0.25 * np.log(credit / income) - 0.02 * (age_years - 40)
             + 0.35 * (edu == "Lower secondary") + 0.3 * (inc_type == "Unemployed") + 0.2 * (contract == "Cash loans"))
    target = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    days_emp = -emp_years * 365.25
    days_emp[inc_type == "Pensioner"] = 365243
    df = pd.DataFrame({
        "SK_ID_CURR": np.arange(100000, 100000 + n), "TARGET": target,
        "NAME_CONTRACT_TYPE": contract,
        "CODE_GENDER": rng.choice(["F", "M", "XNA"], n, p=[0.65, 0.349, 0.001]),
        "FLAG_OWN_CAR": rng.choice(["Y", "N"], n), "FLAG_OWN_REALTY": rng.choice(["Y", "N"], n, p=[0.7, 0.3]),
        "CNT_CHILDREN": rng.poisson(0.4, n), "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity, "AMT_GOODS_PRICE": credit * rng.uniform(0.85, 1.0, n),
        "NAME_INCOME_TYPE": inc_type, "NAME_EDUCATION_TYPE": edu,
        "NAME_FAMILY_STATUS": rng.choice(["Married", "Single / not married", "Civil marriage", "Separated"], n),
        "NAME_HOUSING_TYPE": rng.choice(["House / apartment", "With parents", "Rented apartment"], n, p=[0.88, 0.07, 0.05]),
        "DAYS_BIRTH": -age_years * 365.25, "DAYS_EMPLOYED": days_emp,
        "OCCUPATION_TYPE": rng.choice(["Laborers", "Core staff", "Sales staff", "Managers", None], n),
        "REGION_RATING_CLIENT": rng.choice([1, 2, 3], n, p=[0.1, 0.75, 0.15]),
        "ORGANIZATION_TYPE": rng.choice(["Business Entity Type 3", "XNA", "Self-employed", "Other"], n),
        "EXT_SOURCE_1": ext[:, 0], "EXT_SOURCE_2": ext[:, 1], "EXT_SOURCE_3": ext[:, 2],
        "FLAG_DOCUMENT_3": rng.choice([0, 1], n, p=[0.3, 0.7]), "FLAG_DOCUMENT_6": rng.choice([0, 1], n, p=[0.9, 0.1]),
    })
    for c in ("EXT_SOURCE_1", "EXT_SOURCE_3"):
        df.loc[rng.uniform(size=n) < (0.56 if c.endswith("1") else 0.2), c] = np.nan
    df.loc[rng.uniform(size=n) < 0.003, "AMT_INCOME_TOTAL"] *= 40  # valores extremos
    return df


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    make(int(sys.argv[2]) if len(sys.argv) > 2 else 40000).to_csv(out, index=False)
    print("Escrito", out)
