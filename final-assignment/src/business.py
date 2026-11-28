"""Traducción del modelo a decisión de negocio y valor económico.

Decisión propuesta: el X % de solicitantes con mayor riesgo predicho recibe una acción
distinta a la aprobación automática (rechazo o contraoferta con menor monto/más garantías).

Valor económico (frente a aprobar a todos):
    Valor neto = Pérdida evitada - Margen perdido
    Pérdida evitada = Σ_{marcados que habrían caído en impago} Monto_crédito × LGD × realización
    Margen perdido  = Σ_{marcados que habrían pagado}          Monto_crédito × margen
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg


def policy_value(y, p, credit, frac: float, lgd: float, margin: float,
                 realization: float = 1.0) -> dict:
    y, p, credit = np.asarray(y), np.asarray(p), np.asarray(credit, dtype=float)
    k = int(round(len(y) * frac))
    idx = np.argsort(-p)[:k]
    avoided = float((y[idx] * credit[idx]).sum() * lgd * realization)
    lost = float(((1 - y[idx]) * credit[idx]).sum() * margin)
    return {
        "fraction": frac, "n_flagged": k,
        "avoided_loss": avoided, "lost_margin": lost, "net_value": avoided - lost,
        "per_1000_applications": (avoided - lost) / max(len(y), 1) * 1000,
    }


def sweep(y, p, credit, lgd, margin, realization=1.0, max_frac=0.5, step=0.01) -> pd.DataFrame:
    fracs = np.round(np.arange(0.0, max_frac + 1e-9, step), 4)
    return pd.DataFrame([policy_value(y, p, credit, f, lgd, margin, realization) for f in fracs])


def best_fraction(sweep_df: pd.DataFrame) -> float:
    return float(sweep_df.loc[sweep_df["net_value"].idxmax(), "fraction"])


def scenario_table(y, p, credit, frac: float, scenarios: dict | None = None) -> pd.DataFrame:
    scenarios = scenarios or cfg.SCENARIOS
    rows = []
    for name, s in scenarios.items():
        v = policy_value(y, p, credit, frac, s["lgd"], s["margin"], s["realization"])
        rows.append({"escenario": name, **s, **{k: v[k] for k in
                     ("avoided_loss", "lost_margin", "net_value", "per_1000_applications")}})
    return pd.DataFrame(rows)


def break_even_margin(y, p, credit, frac: float, lgd: float, realization: float = 1.0) -> float:
    """Margen sobre el cual la política deja de crear valor (análisis de sensibilidad)."""
    y, p, credit = np.asarray(y), np.asarray(p), np.asarray(credit, dtype=float)
    k = int(round(len(y) * frac))
    idx = np.argsort(-p)[:k]
    avoided = (y[idx] * credit[idx]).sum() * lgd * realization
    good_credit = ((1 - y[idx]) * credit[idx]).sum()
    return float(avoided / good_credit) if good_credit > 0 else float("nan")
