"""Gráficos del EDA y de la evaluación.

Cada función guarda la figura en outputs/figures/ y DEVUELVE un texto de lectura (qué se
observa) calculado a partir de los datos, para que la interpretación nunca se desincronice
de lo que muestra el gráfico.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from . import config as cfg

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10, "font.size": 10,
})


def _save(fig, name: str) -> str:
    cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = cfg.FIG_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    return str(path)


# ----------------------------------------------------------------------- EDA
def plot_target_distribution(df: pd.DataFrame):
    counts = df[cfg.TARGET].value_counts().sort_index()
    pct = counts / counts.sum() * 100
    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar(["Pagó (0)", "Impago (1)"], counts.values, color=[cfg.COLOR_OK, cfg.COLOR_DEFAULT])
    for b, c, p in zip(bars, counts.values, pct.values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{c:,}\n({p:.1f}%)", ha="center", va="bottom")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Número de solicitantes")
    ax.set_title("Sólo 1 de cada %d solicitantes cae en impago: clases muy desbalanceadas" % round(100 / pct.iloc[1]))
    _save(fig, "01_distribucion_objetivo")
    return (f"El {pct.iloc[1]:.1f}% de los solicitantes tuvo dificultades de pago. Con clases tan desbalanceadas, "
            f"la exactitud (accuracy) es engañosa (predecir 'todos pagan' acierta {pct.iloc[0]:.1f}%): "
            "usamos ROC-AUC, PR-AUC y captura de impagos por decil.")


def plot_missing(df: pd.DataFrame, top: int = 15):
    miss = (df.isna().mean() * 100).sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(miss.index, miss.values, color=cfg.COLOR_NEUTRAL)
    ax.set_xlabel("% de valores nulos")
    ax.set_title(f"Las {top} variables con más datos faltantes")
    ax.set_xlim(0, 100)
    _save(fig, "02_valores_nulos")
    return (f"{(df.isna().mean() > 0).sum()} de {df.shape[1]} variables tienen nulos; la peor ({miss.index[-1]}) "
            f"tiene {miss.values[-1]:.0f}% faltante. Los modelos de gradiente manejan nulos de forma nativa "
            "y el patrón de faltantes puede ser informativo (p. ej. clientes sin historial externo).")


def _rate_by_category(df, col, min_share=0.01):
    g = df.groupby(col, dropna=False)[cfg.TARGET].agg(["mean", "size"])
    g = g[g["size"] >= min_share * len(df)].sort_values("mean")
    return g


def plot_default_rate_by_category(df: pd.DataFrame, col: str, fname: str, label: str):
    if col not in df:
        return f"(variable {col} no disponible)"
    g = _rate_by_category(df, col)
    overall = df[cfg.TARGET].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(g) + 1.8))
    ax.barh(g.index.astype(str), g["mean"] * 100, color=cfg.COLOR_DEFAULT)
    ax.axvline(overall, color="black", ls="--", lw=1, label=f"Promedio general ({overall:.1f}%)")
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(m * 100 + 0.1, i, f"{m*100:.1f}%  (n={n:,})", va="center", fontsize=8)
    ax.set_xlabel("Tasa de impago (% de solicitantes)")
    ax.set_title(f"Tasa de impago según {label}")
    ax.legend(loc="lower right", frameon=False)
    ax.set_xlim(0, g["mean"].max() * 100 * 1.35)
    _save(fig, fname)
    hi, lo = g.index[-1], g.index[0]
    return (f"Según {label}, la tasa de impago va de {g['mean'].iloc[0]*100:.1f}% ('{lo}') a "
            f"{g['mean'].iloc[-1]*100:.1f}% ('{hi}'), frente a {overall:.1f}% en general. "
            "Es una asociación (no prueba causalidad) que sugiere segmentos para revisión prioritaria.")


def plot_rate_by_bins(df: pd.DataFrame, col: str, fname: str, label: str, q: int = 10, unit: str = ""):
    if col not in df or df[col].notna().sum() < 100:
        return f"(variable {col} no disponible)"
    s = df[[col, cfg.TARGET]].dropna()
    bins = pd.qcut(s[col], q=q, duplicates="drop")
    g = s.groupby(bins, observed=True)[cfg.TARGET].mean() * 100
    mids = [iv.mid for iv in g.index]
    overall = df[cfg.TARGET].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(mids, g.values, marker="o", color=cfg.COLOR_DEFAULT)
    ax.axhline(overall, color="black", ls="--", lw=1, label=f"Promedio general ({overall:.1f}%)")
    ax.set_xlabel(f"{label}{(' (' + unit + ')') if unit else ''} — deciles de la población")
    ax.set_ylabel("Tasa de impago (%)")
    ax.set_title(f"Tasa de impago por decil de {label}")
    ax.legend(frameon=False)
    _save(fig, fname)
    ratio = g.max() / max(g.min(), 1e-9)
    return (f"La tasa de impago pasa de {g.min():.1f}% a {g.max():.1f}% entre deciles de {label} "
            f"(una diferencia de {ratio:.1f}×): la variable separa bien a buenos y malos pagadores.")


def plot_distribution_by_target(df: pd.DataFrame, col: str, fname: str, label: str):
    if col not in df or df[col].notna().sum() < 100:
        return f"(variable {col} no disponible)"
    fig, ax = plt.subplots(figsize=(7, 4))
    for t, color, name in ((0, cfg.COLOR_OK, "Pagó"), (1, cfg.COLOR_DEFAULT, "Impago")):
        ax.hist(df.loc[df[cfg.TARGET] == t, col].dropna(), bins=40, density=True, alpha=0.55,
                color=color, label=name)
    ax.set_xlabel(label)
    ax.set_ylabel("Densidad")
    ax.set_title(f"Distribución de {label} según el resultado del préstamo")
    ax.legend(frameon=False)
    _save(fig, fname)
    m0 = df.loc[df[cfg.TARGET] == 0, col].mean()
    m1 = df.loc[df[cfg.TARGET] == 1, col].mean()
    direction = "menor" if m1 < m0 else "mayor"
    return (f"El promedio de {label} es {m1:.3f} en quienes cayeron en impago vs. {m0:.3f} en quienes pagaron "
            f"({direction} en impagos). Es candidata a variable clave del modelo.")


def plot_target_correlations(df: pd.DataFrame, top: int = 15):
    num = df.select_dtypes(include="number").drop(columns=[c for c in (cfg.ID_COL,) if c in df], errors="ignore")
    corr = num.corr(numeric_only=True)[cfg.TARGET].drop(cfg.TARGET).dropna()
    sel = corr.reindex(corr.abs().sort_values(ascending=False).head(top).index)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(sel.index, sel.values, color=[cfg.COLOR_DEFAULT if v > 0 else cfg.COLOR_OK for v in sel.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Correlación de Pearson con TARGET (impago)")
    ax.set_title(f"Variables numéricas más correlacionadas con el impago (top {top})")
    _save(fig, "08_correlaciones_objetivo")
    return (f"Las correlaciones lineales son débiles (máx. |r| = {sel.abs().max():.2f}, variable "
            f"{sel.abs().idxmax()}): ninguna variable por sí sola predice el impago, lo que justifica un modelo "
            "que combine muchas señales. Correlación no implica causalidad.")


# ------------------------------------------------------------------ evaluación
def plot_roc(y, preds: dict):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    colors = [cfg.COLOR_NEUTRAL, cfg.COLOR_DEFAULT, cfg.COLOR_OK]
    for (name, p), c in zip(preds.items(), colors):
        fpr, tpr, _ = roc_curve(y, p)
        from sklearn.metrics import roc_auc_score
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC = {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="black", lw=1, label="Azar (AUC = 0.500)")
    ax.set_xlabel("Tasa de falsos positivos (buenos pagadores marcados como riesgosos)")
    ax.set_ylabel("Tasa de verdaderos positivos (impagos detectados)")
    ax.set_title("Curva ROC en el conjunto de prueba")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "09_curva_roc")


def plot_gains(gains_main: pd.DataFrame, gains_base: pd.DataFrame, chosen_frac: float):
    x = [0] + (gains_main["decil_riesgo"] * 10).tolist()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(x, [0] + gains_main["captura_acumulada_%"].tolist(), marker="o", color=cfg.COLOR_OK, label="Modelo principal")
    ax.plot(x, [0] + gains_base["captura_acumulada_%"].tolist(), marker="o", color=cfg.COLOR_NEUTRAL, label="Baseline (reg. logística)")
    ax.plot([0, 100], [0, 100], ls="--", color="black", lw=1, label="Sin modelo (al azar)")
    ax.axvline(chosen_frac * 100, color=cfg.COLOR_ACCENT, lw=2, label=f"Umbral propuesto ({chosen_frac*100:.0f}% marcado)")
    ax.set_xlabel("% de solicitantes marcados (de mayor a menor riesgo)")
    ax.set_ylabel("% de impagos capturados")
    ax.set_title("Curva de captura: cuántos impagos se detectan al priorizar por riesgo")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "10_curva_captura")


def plot_decile_default_rate(gains: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(gains["decil_riesgo"].astype(str), gains["tasa_impago_%"], color=cfg.COLOR_DEFAULT)
    ax.axhline(gains["impagos"].sum() / gains["solicitantes"].sum() * 100, color="black", ls="--", lw=1,
               label="Promedio general")
    ax.set_xlabel("Decil de riesgo predicho (1 = 10% más riesgoso)")
    ax.set_ylabel("Tasa de impago observada (%)")
    ax.set_title("El riesgo predicho ordena a los clientes: la tasa real cae decil a decil")
    ax.legend(frameon=False)
    _save(fig, "11_tasa_por_decil")
    return (f"En el decil más riesgoso la tasa real de impago es {gains['tasa_impago_%'].iloc[0]:.1f}% y en el menos "
            f"riesgoso {gains['tasa_impago_%'].iloc[-1]:.1f}% ({gains['tasa_impago_%'].iloc[0] / max(gains['tasa_impago_%'].iloc[-1], 1e-9):.0f}× de diferencia).")


def plot_confusion(m: dict):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cm, cmap="Blues")
    labels = [["Verdaderos negativos\n(pagan, aprobados)", "Falsos positivos\n(pagan, marcados)"],
              ["Falsos negativos\n(impago, aprobados)", "Verdaderos positivos\n(impago, marcados)"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{labels[i][j]}", ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Aprobado", "Marcado (alto riesgo)"])
    ax.set_yticks([0, 1], ["Pagó", "Impago"])
    ax.set_xlabel("Decisión del modelo")
    ax.set_ylabel("Resultado real")
    ax.set_title(f"Matriz de confusión marcando al {m['fraction']*100:.0f}% más riesgoso")
    _save(fig, "12_matriz_confusion")


def plot_importance(imp: pd.DataFrame, top: int = 15):
    sel = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(sel["variable"], sel["caida_auc"], xerr=sel["desv"], color=cfg.COLOR_OK)
    ax.set_xlabel("Caída del ROC-AUC al barajar la variable (mayor = más importante)")
    ax.set_title(f"Variables que más pesan en el modelo (top {top})")
    _save(fig, "13_importancia_variables")


def plot_value_curve(sweep_df: pd.DataFrame, chosen_frac: float, name: str = "Base"):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(sweep_df["fraction"] * 100, sweep_df["net_value"] / 1e6, color=cfg.COLOR_OK, lw=2)
    ax.axvline(chosen_frac * 100, color=cfg.COLOR_ACCENT, lw=2, label=f"Umbral elegido ({chosen_frac*100:.0f}%)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("% de solicitantes marcados como alto riesgo")
    ax.set_ylabel("Valor neto vs. aprobar a todos (millones, moneda del dataset)")
    ax.set_title(f"Valor neto según el umbral — escenario {name}")
    ax.legend(frameon=False)
    _save(fig, "14_valor_vs_umbral")


def plot_scenarios(tbl: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = [cfg.COLOR_NEUTRAL, cfg.COLOR_OK, cfg.COLOR_ACCENT]
    bars = ax.bar(tbl["escenario"], tbl["net_value"] / 1e6, color=colors[: len(tbl)])
    for b, v in zip(bars, tbl["net_value"] / 1e6):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:,.1f} M", ha="center", va="bottom")
    ax.set_ylabel("Valor neto (millones, moneda del dataset)")
    ax.set_title("Análisis de sensibilidad: valor neto por escenario")
    vals = tbl["net_value"] / 1e6
    lo, hi = min(0.0, vals.min()), max(0.0, vals.max())
    pad = (hi - lo) * 0.2 or 1.0
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylim(lo - (pad if lo < 0 else 0), hi + pad)
    _save(fig, "15_sensibilidad_escenarios")
