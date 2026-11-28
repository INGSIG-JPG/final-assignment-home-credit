"""Construye notebooks/final_assignment.ipynb (JSON nbformat 4.5) sin depender de Jupyter.

Uso:  python tools/build_notebook.py
El notebook generado NO trae salidas guardadas: se ejecuta con
'Restart Kernel and Run All' (o: jupyter nbconvert --to notebook --execute --inplace ...).
"""
import json
import uuid
from pathlib import Path

cells = []


def md(text: str):
    cells.append({"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {},
                  "source": text.strip("\n").splitlines(keepends=True)})


def code(text: str):
    cells.append({"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n").splitlines(keepends=True)})


# ------------------------------------------------------------------ 1. contexto
md("""
# Asignación final — GCI World 2026 September
## Reducir pérdidas por impago en Home Credit con un modelo de riesgo de crédito

**Rol:** data scientist en una consultora de TI. **Cliente:** Home Credit, proveedor internacional de crédito al consumo
que atiende a personas con poco o ningún historial crediticio.

**Cadena lógica del proyecto:** datos → hallazgos (EDA) → modelo → decisión empresarial → impacto medible.

> Cómo ejecutar: coloca `application_train.csv` en `data/raw/` (ver `data/README.md`) y usa
> **Kernel ▸ Restart & Run All**. Todas las rutas son relativas y la semilla es fija (`SEED = 42`).
""")

md("""
## 1. Contexto de negocio (Business context)

Home Credit presta a personas con historial crediticio escaso o inexistente, un segmento donde las fuentes
tradicionales de información (buró de crédito) dicen poco. Aprobar a quien no pagará destruye capital; rechazar a
quien sí pagaría destruye ingresos y deja sin acceso a crédito a clientes legítimos. El análisis de mercado con fuentes
externas (inclusión financiera, crédito digital, evidencia académica sobre ML en scoring) está en
`references/references.md` y en las diapositivas 3 y 4.

## 2. Pregunta de investigación

> **¿Podemos ordenar a los solicitantes por su probabilidad de impago lo bastante bien como para actuar sobre el grupo
> más riesgoso (rechazo o contraoferta) y generar valor económico neto, sin aumentar el rechazo de buenos pagadores más
> de lo que el negocio tolera?**

- **Unidad de observación:** una solicitud de préstamo (un cliente por fila, `SK_ID_CURR`).
- **Variable objetivo:** `TARGET` = 1 si el cliente tuvo dificultades de pago; 0 en caso contrario.
- **Decisión que cambia:** de «aprobar casi todo con reglas fijas» a «aprobación escalonada por riesgo predicho».
""")

md("## 3. Importar librerías y configuración")
code("""
import sys, warnings
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()   # ruta relativa: funciona en cualquier PC
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from src import config as cfg
from src import preprocessing as prep
from src import modeling as mdl
from src import business as biz
from src import visualization as viz
from src import pipeline as pl

plt.rcParams["figure.max_open_warning"] = 0
pd.set_option("display.max_columns", 40, "display.width", 140, "display.float_format", "{:,.3f}".format)
cfg.ensure_dirs()
np.random.seed(cfg.SEED)
print("Semilla:", cfg.SEED, "| Datos:", cfg.DATA_DIR.relative_to(ROOT) if cfg.DATA_DIR.is_relative_to(ROOT) else cfg.DATA_DIR)


def lectura(texto: str):
    print("\\n📌 Lectura:", texto, "\\n")
""")

# --------------------------------------------------------------------- 4. carga
md("## 4. Carga de datos\nFuente: competición Kaggle *Home Credit Default Risk* (`application_train.csv`). Ver `data/README.md`.")
code("""
df_raw = prep.load_application()
print(f"Filas: {df_raw.shape[0]:,} | Columnas: {df_raw.shape[1]}")
display(df_raw.head(3))
""")

# --------------------------------------------------------------- 5. comprensión
md("## 5. Comprensión inicial de los datos")
code("""
u = prep.understand(df_raw)
display(pd.Series(u, name="valor").to_frame())
display(prep.dtype_table(df_raw).head(15))
""")
md("""
**Qué buscamos:** tamaño, tipos de variables, unidad de observación y la tasa de la clase positiva. No hay variable
temporal explícita (cada fila es una solicitud), por lo que la evaluación usa partición aleatoria estratificada.
""")

# ------------------------------------------------------------------ 6. limpieza
md("## 6. Calidad de datos y limpieza")
code("""
q = prep.quality_report(df_raw)
print("Variables con nulos:", q["n_cols_with_nulls"], "| con >50% de nulos:", q["n_cols_over_50pct_nulls"])
print("Filas duplicadas:", q["duplicated_rows"], "| IDs duplicados:", q["duplicated_ids"])
display(q["anomalies"])
display(q["rare_categories"].head(10))
""")
md("""
**Decisiones de limpieza (sin usar el objetivo, por lo tanto sin fuga):**
`DAYS_EMPLOYED = 365243` es un valor centinela → se convierte a nulo y se crea la bandera `DAYS_EMPLOYED_ANOM`;
la categoría `XNA` se trata como nulo; los nulos se imputan **dentro** del pipeline, ajustados sólo con entrenamiento.
**Fuga de información:** `EXT_SOURCE_*` son puntajes externos disponibles al momento de la solicitud (uso legítimo,
pero implican dependencia de un tercero); ninguna columna del archivo registra el desenlace posterior al préstamo.
""")
code("""
df_clean = prep.clean(df_raw)
print("Filas tras limpieza:", len(df_clean))
""")

# ----------------------------------------------------------------------- 7 EDA
md("## 7. Análisis exploratorio (EDA)\nCada grupo de gráficos termina con una lectura calculada desde los datos y su implicación para el modelo.")
code("""
df_feat = prep.add_features(df_clean)   # ratios de negocio (ver sección 9); se usan también en el EDA
insights = {}
""")
md("### 7.1 Variable objetivo y datos faltantes")
code("""
insights["target"] = viz.plot_target_distribution(df_raw); plt.show(); lectura(insights["target"])
insights["missing"] = viz.plot_missing(df_raw); plt.show(); lectura(insights["missing"])
""")
md("**Implicación:** clases desbalanceadas → métricas ROC-AUC/PR-AUC y captura por decil; nulos → modelo que los maneje de forma nativa.")
md("### 7.2 Diferencias entre segmentos")
code("""
insights["education"] = viz.plot_default_rate_by_category(df_feat, "NAME_EDUCATION_TYPE", "03_impago_educacion", "nivel educativo"); plt.show(); lectura(insights["education"])
insights["income_type"] = viz.plot_default_rate_by_category(df_feat, "NAME_INCOME_TYPE", "04_impago_tipo_ingreso", "tipo de ingreso"); plt.show(); lectura(insights["income_type"])
insights["contract"] = viz.plot_default_rate_by_category(df_feat, "NAME_CONTRACT_TYPE", "05_impago_tipo_contrato", "tipo de contrato"); plt.show(); lectura(insights["contract"])
""")
md("**Implicación:** los segmentos con tasa de impago muy superior al promedio merecen revisión prioritaria; sin embargo, estas son asociaciones, no causas.")
md("### 7.3 Variables numéricas clave")
code("""
insights["ext_source"] = viz.plot_rate_by_bins(df_feat, "EXT_SOURCE_MEAN", "06_impago_ext_source", "puntaje externo promedio (EXT_SOURCE)"); plt.show(); lectura(insights["ext_source"])
insights["ext_dist"] = viz.plot_distribution_by_target(df_feat, "EXT_SOURCE_MEAN", "07c_dist_ext_source", "puntaje externo promedio"); plt.show(); lectura(insights["ext_dist"])
insights["age"] = viz.plot_rate_by_bins(df_feat, "AGE_YEARS", "07_impago_edad", "edad", unit="años"); plt.show(); lectura(insights["age"])
insights["credit_income"] = viz.plot_rate_by_bins(df_feat, "CREDIT_INCOME_RATIO", "07b_impago_credito_ingreso", "ratio crédito/ingreso", unit="veces el ingreso anual"); plt.show(); lectura(insights["credit_income"])
insights["corr"] = viz.plot_target_correlations(df_feat); plt.show(); lectura(insights["corr"])
""")
md("""
**Hipótesis que el EDA genera para el modelo:** (1) los puntajes externos y la capacidad de pago (ratios
crédito/ingreso, anualidad/ingreso) separan buenos y malos pagadores; (2) ninguna variable sola basta (|r| bajas), por
lo que se necesita un modelo que combine señales y capture no linealidades.
""")

# ----------------------------------------------------------------- 8 problema
md("""
## 8. Definición del problema de modelado

| Elemento | Definición |
|---|---|
| **Tipo de problema** | Clasificación binaria con clases desbalanceadas (probabilidad de impago) |
| **Variable objetivo** | `TARGET` (1 = impago) |
| **Población** | Solicitantes del archivo `application_train.csv` |
| **Predictores** | Datos de la solicitud (demográficos, ingreso, monto, empleo, vivienda, puntajes externos) + ratios derivados. Se excluye `CODE_GENDER` (atributo protegido) y el identificador |
| **Métrica principal** | **ROC-AUC**: mide qué tan bien el modelo *ordena* a los clientes por riesgo; es independiente del umbral y estándar del sector |
| **Métricas de apoyo** | PR-AUC (clases desbalanceadas), KS, captura de impagos por decil, matriz de confusión al umbral elegido |
| **Criterio de éxito de negocio** | Valor económico neto positivo frente a aprobar a todos, incluso en el escenario conservador |

*Por qué no accuracy:* con un % bajo de impagos, predecir «todos pagan» ya acierta casi siempre y no sirve.
""")

# ------------------------------------------------------------ 9 features
md("## 9. Ingeniería de variables")
code("""
nuevas = [c for c in df_feat.columns if c not in df_raw.columns]
print("Variables nuevas:", nuevas)
cat, num = prep.feature_lists(df_feat)
print(f"Predictores: {len(cat)} categóricos + {len(num)} numéricos = {len(cat)+len(num)}")
""")
md("Los ratios crédito/ingreso, anualidad/ingreso y plazo implícito aproximan la **capacidad de pago**; son interpretables para un comité de riesgo.")

# ------------------------------------------------------------ 10 split
md("""
## 10. División entrenamiento / prueba (y control de fuga)
Partición **estratificada 80/20** con semilla fija. El conjunto de prueba se aparta **antes** de ajustar imputadores, escaladores
o modelos (todo vive en un `Pipeline`), y la elección del umbral de decisión se hace con predicciones fuera de pliegue del
entrenamiento, **nunca con la prueba**. Se usa además **validación cruzada estratificada** en entrenamiento.
""")
code("""
X_tr, X_te, y_tr, y_te = prep.split_data(df_feat)
pd.DataFrame({"filas": [len(X_tr), len(X_te)], "tasa_impago_%": [100*y_tr.mean(), 100*y_te.mean()]},
             index=["entrenamiento", "prueba"])
""")

# ------------------------------------------------- 11-13 modelos y evaluación
md("""
## 11. Modelo base (baseline)
- **Referencia trivial:** predice la tasa base para todos (AUC = 0,5).
- **Baseline interpretable:** Regresión Logística (estándar histórico del scoring): imputación por mediana, escalado, one-hot de categorías.

## 12. Modelo principal: Gradient Boosting (HistGradientBoosting)
**Por qué:** es adecuado para clasificación tabular con relaciones no lineales e interacciones, maneja nulos y categóricas de forma nativa
y permite **ordenar** clientes por riesgo. **Limitaciones:** menos interpretable que la logística (se compensa con importancia por
permutación) y sensible a deriva si cambia la población. No se elige sólo por métrica: se compara contra el baseline y contra el valor económico.
""")
code("""
print(mdl.make_baseline(cat, num).steps[-1][1])
print(mdl.make_main(cat, num).steps[-1][1])
""")
code("""
# Validación cruzada + ajuste final + predicciones en prueba (puede tardar varios minutos con los 307 mil registros)
res = pl.fit_and_evaluate(df_feat)
""")

md("## 13. Evaluación del modelo")
code("""
ev = {k: mdl.evaluate(res["y_te"], res[k]) for k in ("p_dummy", "p_base", "p_main")}
tabla = pd.DataFrame(ev, index=["roc_auc", "pr_auc", "ks", "brier", "base_rate"]).T
tabla.index = ["Referencia trivial", "Baseline: Regresión Logística", "Principal: Gradient Boosting"]
tabla["cv_roc_auc (media ± desv.)"] = ["—",
    f"{res['cv_base'].mean():.4f} ± {res['cv_base'].std():.4f}",
    f"{res['cv_main'].mean():.4f} ± {res['cv_main'].std():.4f}"]
display(tabla)
dauc = ev["p_main"]["roc_auc"] - ev["p_base"]["roc_auc"]
lectura(f"El modelo principal obtiene ROC-AUC = {ev['p_main']['roc_auc']:.3f} en prueba frente a {ev['p_base']['roc_auc']:.3f} del baseline "
        f"({dauc:+.3f}). En lenguaje de negocio: ordena a los solicitantes por riesgo mejor que el azar (0,500) y "
        + ("mejor" if dauc > 0 else "no mejor")
        + " que la regresión logística.")
""")

md("### 13.1 Elección del umbral de decisión y valor económico")
code("""
res = pl.compute_impact(res)
frac = res["frac"]
print(f"Umbral propuesto: marcar el {frac:.0%} de solicitantes con mayor riesgo (elegido con predicciones fuera de pliegue, escenario Base).")
if not res["policy_creates_value_in_oof"]:
    print("⚠️ Con los supuestos Base, ninguna política crea valor en validación; se muestra un umbral exploratorio del 10 %.")
pl.make_model_figures(res)
""")
code("""
viz.plot_roc(res["y_te"], {"Baseline (reg. logística)": res["p_base"], "Modelo principal (Gradient Boosting)": res["p_main"]}); plt.show()
viz.plot_gains(res["gains_main"], res["gains_base"], frac); plt.show()
c = res["conf"]
lectura(f"Al marcar el {frac:.0%} más riesgoso (n = {c['n_flagged']:,} en prueba) se detecta el {c['recall']:.1%} de los impagos; "
        f"la tasa de impago en ese grupo es {c['precision']:.1%} vs. {np.mean(res['y_te']):.1%} general (lift {c['lift']:.1f}×).")
txt = viz.plot_decile_default_rate(res["gains_main"]); plt.show(); lectura(txt)
viz.plot_confusion(c); plt.show()
display(res["gains_main"])
""")
md("""
**Matriz de confusión — cómo leerla:** *falsos negativos* (impago aprobado) cuestan LGD × monto; *falsos positivos* (buen pagador marcado)
cuestan el margen que se deja de ganar. Por eso el umbral se elige por **valor económico** y no por accuracy.
""")

# ------------------------------------------------------------ 14 interpretación
md("## 14. Interpretación: ¿qué variables mueven el riesgo?")
code("""
importance = mdl.permutation_importance_raw(res["model_main"], res["X_te"], res["y_te"])
viz.plot_importance(importance); plt.show()
display(importance.head(10))
lectura("Las variables de la parte superior son las que más pérdida de ROC-AUC causan al barajarlas. Son las señales en las que el equipo de riesgo "
        "debe concentrar la verificación de datos y la política de crédito. Importancia ≠ causalidad.")
""")

# ------------------------------------------------------------- 15 impacto
md("""
## 15. Estimación del impacto empresarial

**Fórmula (frente a aprobar a todos):**

`Valor neto = Σ(impagos marcados) Monto × LGD × Realización − Σ(buenos pagadores marcados) Monto × Margen`

**Supuestos declarados (NO provienen de los datos; deben validarse con finanzas/riesgo de Home Credit):**
LGD (pérdida dada el impago), margen neto del préstamo y % de realización en producción. Ver `src/config.py`.
Los tres escenarios son conservador, base y optimista. Moneda: la del dataset (no especificada).
""")
code("""
display(res["scen_main"].round(3))
viz.plot_value_curve(res["sweep_test_base"], frac); plt.show()
viz.plot_scenarios(res["scen_main"]); plt.show()
n_te, n_all = len(res["y_te"]), len(df_raw)
for _, r in res["scen_main"].iterrows():
    print(f"{r['escenario']:<12} valor neto en prueba: {r['net_value']:>16,.0f}  |  por 1.000 solicitudes: {r['per_1000_applications']:>12,.0f}  |  extrapolado a las {n_all:,} solicitudes: {r['net_value']*n_all/n_te:>16,.0f}")
print(f"\\nMargen de equilibrio (escenario Base): la política deja de crear valor si el margen neto supera {res['break_even_margin']:.1%} del monto.")
print("Valor neto con el baseline logístico (mismo umbral):", {k: round(v) for k, v in zip(res['scen_base']['escenario'], res['scen_base']['net_value'])})
""")
md("""
**Propuesta concreta:** aprobación escalonada. (1) Solicitantes en el grupo de mayor riesgo → contraoferta (menor monto/plazo o mayor garantía) o rechazo;
(2) riesgo medio → aprobación con verificación adicional de ingresos; (3) riesgo bajo → aprobación automática y rápida.
**Implementación:** equipo de riesgo de crédito de Home Credit con apoyo de la consultora; piloto A/B en un canal o región, midiendo tasa de impago,
tasa de aprobación y margen. **Proceso que cambia:** de reglas fijas a decisión basada en puntaje.
""")

# --------------------------------------------------------- 16 limitaciones
md("""
## 16. Limitaciones
- **Supuestos económicos** (LGD, margen, realización) no vienen de los datos: la cifra de impacto es una estimación con escenarios, no una certeza.
- **Partición aleatoria**: sin fecha de solicitud no se puede probar estabilidad temporal; en producción habría deriva (Wang & Perkins, 2019).
- **Sesgo de selección**: sólo se observa el desenlace de solicitantes aprobados; no sabemos qué habría pasado con los rechazados históricamente.
- **Equidad y regulación**: se excluye `CODE_GENDER`, pero la edad y otras variables pueden correlacionar con atributos protegidos; se requiere una auditoría de equidad y cumplimiento antes de operar.
- **Dependencia de terceros**: `EXT_SOURCE_*` son puntajes de un proveedor externo (y con muchos nulos).
- **Correlación ≠ causalidad**: los hallazgos del EDA son asociaciones.
- Sólo se usó `application_train.csv`; las tablas de buró e historial (`bureau`, `previous_application`, etc.) son una mejora natural.
""")

# ------------------------------------------------------------ 17 conclusión
md("## 17. Conclusión final y exportación de resultados")
code("""
insights["decile"] = viz.plot_decile_default_rate(res["gains_main"]); plt.close()
metrics = pl.assemble_metrics(df_raw, df_clean, res, importance, insights)
pl.save_all(metrics, res, importance)

t, p, sc = metrics["test"], metrics["policy"], metrics["impact"]["scenarios"]
print("RESUMEN")
print(f"- Problema: {metrics['data']['target_rate']:.1%} de {metrics['data']['n_rows']:,} solicitantes cae en impago.")
print(f"- Modelo principal: Gradient Boosting (HistGradientBoosting) | métrica: ROC-AUC | score en prueba = {t['main']['roc_auc']:.3f} (baseline logístico = {t['baseline']['roc_auc']:.3f}).")
print(f"- Propuesta: tratar con contraoferta/rechazo al {p['fraction']:.0%} más riesgoso; captura {p['recall']:.1%} de los impagos con lift {p['lift']:.1f}×.")
for k, v in sc.items():
    print(f"- Escenario {k}: valor neto en prueba = {v['net_value']:,.0f} (moneda del dataset) | extrapolado a todo el archivo = {v['scaled_to_full_dataset']:,.0f}")
print("\\nArchivos escritos en outputs/ (figures, tables, model_results). Siguiente paso: python -m src.make_slides")
""")

nb = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}

out = Path(__file__).resolve().parents[1] / "notebooks" / "final_assignment.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("Notebook escrito:", out, "| celdas:", len(cells))
