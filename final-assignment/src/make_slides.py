"""Genera la presentación (máx. 15 diapositivas) a partir de los RESULTADOS REALES.

Lee outputs/model_results/metrics.json y las figuras de outputs/figures/, de modo que ninguna cifra
de la presentación se escribe a mano. Produce slides/final_presentation.pptx y, si LibreOffice está
instalado, slides/final_presentation.pdf (si no, exporta el PDF desde PowerPoint: Archivo > Exportar).

Uso:   python -m src.make_slides
       HC_STUDENT_NAME="Nombre Apellido" python -m src.make_slides
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import subprocess

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from . import config as cfg

NAVY = RGBColor(0x1F, 0x2A, 0x44)
BLUE = RGBColor(0x2E, 0x86, 0xAB)
RED = RGBColor(0xD1, 0x49, 0x5B)
GREY = RGBColor(0x6B, 0x72, 0x80)
LIGHT = RGBColor(0xF3, 0xF4, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"
W, H = 13.333, 7.5


# ----------------------------------------------------------------------- helpers
def money(x: float) -> str:
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1e9:
        return f"{sign}{x/1e9:,.2f} mil M"
    if x >= 1e6:
        return f"{sign}{x/1e6:,.1f} M"
    if x >= 1e3:
        return f"{sign}{x/1e3:,.0f} mil"
    return f"{sign}{x:,.0f}"


def new_slide(prs, title: str):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bar = s.shapes.add_shape(1, 0, 0, Inches(W), Inches(1.05))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    tb = s.shapes.add_textbox(Inches(0.5), Inches(0.12), Inches(W - 1.0), Inches(0.85))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.text = title
    p.font.size = Pt(24); p.font.bold = True; p.font.color.rgb = WHITE; p.font.name = FONT
    return s


def text(slide, items, left, top, width, height, size=15, color=NAVY, bullet=True, bold_first=False):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        head, _, rest = it.partition("||") if "||" in it else ("", "", it)
        if head:
            r = p.add_run(); r.text = (("• " if bullet else "") + head + " "); r.font.bold = True
            r.font.size = Pt(size); r.font.color.rgb = BLUE; r.font.name = FONT
            r2 = p.add_run(); r2.text = rest; r2.font.size = Pt(size); r2.font.color.rgb = color; r2.font.name = FONT
        else:
            r = p.add_run(); r.text = ("• " if bullet else "") + it
            r.font.size = Pt(size); r.font.color.rgb = color; r.font.name = FONT
        p.space_after = Pt(7)
    return tb


def picture(slide, name, left, top, max_w, max_h):
    path = cfg.FIG_DIR / f"{name}.png"
    if not path.exists():
        return
    w, h = Image.open(path).size
    scale = min(max_w / w, max_h / h)
    pw, ph = w * scale, h * scale
    slide.shapes.add_picture(str(path), Inches(left + (max_w - pw) / 2), Inches(top + (max_h - ph) / 2),
                             Inches(pw), Inches(ph))


def footer(slide, src: str):
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(H - 0.45), Inches(W - 1.0), Inches(0.35))
    p = tb.text_frame.paragraphs[0]; p.text = src
    p.font.size = Pt(10); p.font.color.rgb = GREY; p.font.name = FONT; p.font.italic = True


def table(slide, rows, left, top, width, col_w, size=13, row_h=0.42):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width),
                                   Inches(row_h * len(rows)))
    t = shape.table
    for j, w in enumerate(col_w):
        t.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j); c.text = str(val)
            para = c.text_frame.paragraphs[0]
            para.font.size = Pt(size); para.font.name = FONT
            para.font.bold = (i == 0)
            para.font.color.rgb = WHITE if i == 0 else NAVY
            c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (LIGHT if i % 2 else WHITE)
    return t


def callout(slide, msg, left, top, width, height, size=15, fill=BLUE):
    box = slide.shapes.add_shape(1, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid(); box.fill.fore_color.rgb = fill; box.line.fill.background()
    tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.2)
    p = tf.paragraphs[0]; p.text = msg
    p.font.size = Pt(size); p.font.bold = True; p.font.color.rgb = WHITE; p.font.name = FONT


# ------------------------------------------------------------------------ deck
def build(metrics: dict) -> Presentation:
    d, cv, t, pol, imp = metrics["data"], metrics["cv"], metrics["test"], metrics["policy"], metrics["impact"]
    ins, scen = metrics.get("insights", {}), imp["scenarios"]
    main, base = t["main"], t["baseline"]
    frac = pol["fraction"]
    net = {k: v["net_value"] for k, v in scen.items()}
    positive_all = all(v > 0 for v in net.values())
    positive_base = net["Base"] > 0
    delta_auc = main["roc_auc"] - base["roc_auc"]
    name = os.environ.get("HC_STUDENT_NAME", "Lázaro [apellido]")
    today = dt.date.today().strftime("%d/%m/%Y")
    top3 = ", ".join(metrics["top_features"][:3])

    if positive_all:
        verdict = "La política crea valor en los tres escenarios."
    elif positive_base:
        verdict = "La política crea valor en el escenario Base y el Optimista; en el Conservador no alcanza."
    else:
        verdict = ("Con los supuestos actuales NO se demuestra valor neto: la recomendación es un piloto controlado "
                   "y calibrar LGD y margen reales antes de escalar.")

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)

    # 1 Portada ---------------------------------------------------------------
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.shapes.add_shape(1, 0, 0, Inches(W), Inches(H)); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
    text(s, ["Aprobar mejor, perder menos"], 0.8, 1.7, 11.5, 1.0, size=44, color=WHITE, bullet=False)
    text(s, ["Un modelo de riesgo de crédito para priorizar solicitudes en Home Credit"], 0.8, 2.9, 11.5, 1.0, size=24, color=RGBColor(0xBF, 0xDB, 0xF7), bullet=False)
    text(s, [f"Estudiante: {name}", "Curso: GCI World 2026 September", f"Fecha: {today}",
             "Cliente: Home Credit — crédito al consumo para personas con poco o ningún historial crediticio"],
         0.8, 4.5, 11.5, 2.2, size=17, color=WHITE, bullet=False)

    # 2 Resumen ejecutivo ----------------------------------------------------
    s = new_slide(prs, "Resumen ejecutivo: priorizar por riesgo reduce pérdidas sin aprobar a ciegas")
    text(s, [
        f"Problema||El {d['target_rate']:.1%} de {d['n_rows']:,} solicitantes cae en impago; hoy el riesgo no se prioriza de forma sistemática.",
        f"Hallazgo||Un modelo Gradient Boosting ordena a los clientes por riesgo (ROC-AUC {main['roc_auc']:.3f} en prueba vs {base['roc_auc']:.3f} del baseline logístico). Las señales dominantes: {top3}.",
        f"Propuesta||Aprobación escalonada: el {frac:.0%} de solicitantes más riesgoso recibe contraoferta o rechazo; el resto, aprobación (con verificación adicional en riesgo medio).",
        f"Resultado||Ese {frac:.0%} concentra el {pol['recall']:.1%} de los impagos (tasa {pol['precision']:.1%} vs {pol['base_rate']:.1%} promedio; lift {pol['lift']:.1f}×).",
        f"Impacto||Valor neto en prueba: {money(net['Conservador'])} / {money(net['Base'])} / {money(net['Optimista'])} (conservador / base / optimista). {verdict}",
    ], 0.6, 1.3, 12.1, 5.4, size=18)
    footer(s, "Cifras del conjunto de prueba (20 % apartado). Impacto basado en supuestos declarados (diapositiva 13).")

    # 3 Contexto de mercado ---------------------------------------------------
    s = new_slide(prs, "Contexto: más personas entran al sistema financiero y los datos alternativos ganan peso")
    text(s, [
        "Inclusión y pagos digitales||En economías de ingreso bajo y medio, el 42 % de los adultos hizo un pago digital en 2024 (35 % en 2021) [1]. Más clientes nuevos, con poca historia en buró.",
        "Segmento de Home Credit||Presta a personas con poco o ningún historial crediticio y ha atendido a más de 100 millones de clientes [2]. Donde el buró dice poco, la calidad del modelo de riesgo es la ventaja competitiva.",
        "Evidencia sobre ML||Random forest y gradient boosting mejoran de forma moderada a la regresión logística ordenando mejor a quienes incumplen; la ventaja decae en horizontes largos y los datos alternativos importan más con historiales escasos [3].",
        "Por qué le importa al cliente||Crece la demanda de crédito del segmento (oportunidad) pero también el riesgo de aprobar mal (amenaza).",
        "Riesgo de no actuar||Seguir con reglas fijas implica perder margen por rechazos injustificados y capital por impagos evitables.",
    ], 0.6, 1.3, 12.1, 5.3, size=18)
    footer(s, "[1] World Bank, Global Findex 2025 (16/07/2025). [2] Home Credit, About us. [3] Wang & Perkins, FRB Boston WP 19-16 (2019). Detalle en references/references.md")

    # 4 Problema --------------------------------------------------------------
    s = new_slide(prs, "Problema: cada préstamo aprobado a ciegas puede costar capital; cada rechazo injusto, ingresos")
    text(s, [
        f"Qué ocurre||{d['n_defaults']:,} de {d['n_rows']:,} solicitantes ({d['target_rate']:.1%}) tuvo dificultades de pago.",
        "Por qué importa||Cada impago pierde monto × LGD; cada buen cliente rechazado pierde su margen. Ambos errores cuestan, pero distinto.",
        "Quién se ve afectado||Riesgo de crédito (pérdidas), ventas/canales (aprobaciones) y los clientes (acceso a crédito justo).",
        "Evidencia en los datos||La tasa de impago varía con el puntaje externo, la capacidad de pago y el segmento (ver EDA).",
        "Decisión a cambiar||Pasar de «reglas fijas» a «decisión por puntaje de riesgo» con tres vías: aprobar, verificar, contraofertar/rechazar.",
        "Frente a no hacer nada||Sin modelo, marcar al azar el mismo % de clientes capturaría sólo ese mismo % de los impagos.",
    ], 0.6, 1.3, 12.1, 5.4, size=18)
    footer(s, "Fuente de datos: Kaggle, Home Credit Default Risk (application_train.csv).")

    # 5 Datos y calidad -------------------------------------------------------
    q = metrics.get("quality", {})
    s = new_slide(prs, f"Datos: {d['n_rows']:,} solicitudes, objetivo desbalanceado y datos faltantes manejables")
    text(s, [
        f"Dataset||{d['n_rows']:,} filas × {d['n_cols']} columnas ({d['n_numeric']} numéricas, {d['n_categorical']} categóricas). Unidad: una solicitud/cliente.",
        f"Objetivo||TARGET = 1 si hubo impago: {d['target_rate']:.1%} de los casos.",
        f"Calidad||{q.get('n_cols_with_nulls', '?')} variables con nulos ({q.get('n_cols_over_50pct_nulls', '?')} con >50 %); {q.get('duplicated_rows', '?')} filas duplicadas.",
        "Anomalías||DAYS_EMPLOYED=365243 (centinela) → nulo + bandera; categoría XNA → nulo.",
        "Fuga||Imputación y escalado sólo dentro del pipeline; prueba apartada antes.",
    ], 0.5, 1.25, 5.6, 5.5, size=14)
    picture(s, "01_distribucion_objetivo", 6.3, 1.25, 3.3, 3.0)
    picture(s, "02_valores_nulos", 9.6, 1.25, 3.4, 3.0)
    text(s, [ins.get("target", ""), ins.get("missing", "")], 6.3, 4.4, 6.6, 2.5, size=12, bullet=True)
    footer(s, "Gráficos: elaboración propia con los datos de Home Credit (Kaggle).")

    # 6 EDA hallazgos ---------------------------------------------------------
    s = new_slide(prs, "EDA: los puntajes externos, la capacidad de pago y el segmento separan buenos y malos pagadores")
    picture(s, "06_impago_ext_source", 0.4, 1.2, 4.2, 3.2)
    picture(s, "07b_impago_credito_ingreso", 4.6, 1.2, 4.2, 3.2)
    picture(s, "03_impago_educacion", 8.8, 1.2, 4.3, 3.2)
    text(s, [ins.get("ext_source", ""), ins.get("credit_income", ""), ins.get("education", ""),
             "Implicación: usamos estas señales (y sus ratios) como predictores; son asociaciones, no causas."],
         0.5, 4.5, 12.3, 2.5, size=13)
    footer(s, "Gráficos: elaboración propia. Tasas de impago por decil/segmento sobre todo el archivo.")

    # 7 Definición del problema de modelado -----------------------------------
    s = new_slide(prs, "Problema de modelado: predecir la probabilidad de impago de cada solicitante")
    table(s, [["Elemento", "Definición"],
              ["Tipo de problema", "Clasificación binaria, clases desbalanceadas"],
              ["Variable objetivo", "TARGET (1 = impago)"],
              ["Población", f"{d['n_rows']:,} solicitantes (entrenamiento {d['n_train']:,} / prueba {d['n_test']:,})"],
              ["Predictores", f"{d['n_features']} variables (solicitud + ratios de capacidad de pago); sin género ni ID"],
              ["Métrica principal", "ROC-AUC: qué tan bien ordena a los clientes por riesgo"],
              ["Apoyo", "PR-AUC, KS, captura por decil, matriz de confusión"],
              ["Éxito de negocio", "Valor económico neto > 0 vs aprobar a todos"]],
          0.6, 1.4, 12.1, [3.0, 9.1], size=15, row_h=0.62)
    footer(s, "Se excluye CODE_GENDER por ser un atributo protegido.")

    # 8 Metodología -----------------------------------------------------------
    s = new_slide(prs, "Metodología: partición estratificada, validación cruzada y comparación contra un baseline")
    text(s, [
        f"Partición||80 % entrenamiento / 20 % prueba, estratificada, semilla {metrics['seed']}. La prueba no se toca hasta la evaluación final.",
        "Preprocesamiento||Nulos y escalado dentro de un Pipeline ajustado sólo con entrenamiento (sin fuga).",
        f"Validación||{cv['folds']} pliegues estratificados; predicciones fuera de pliegue para elegir el umbral sin usar la prueba.",
        "Baseline||Regresión logística: estándar interpretable del scoring.",
        "Modelo principal||Gradient Boosting (HistGradientBoosting): captura no linealidades e interacciones, maneja nulos y categorías.",
        "Por qué no sólo la métrica más alta||Se compara también por valor económico y se declaran sus limitaciones (menos interpretable, sensible a deriva).",
    ], 0.6, 1.3, 12.1, 5.4, size=18)
    footer(s, "Librería: scikit-learn (documentación en referencias).")

    # 9 Resultados ------------------------------------------------------------
    s = new_slide(prs, f"Resultados: Gradient Boosting obtiene ROC-AUC {main['roc_auc']:.3f} en prueba (baseline {base['roc_auc']:.3f})")
    table(s, [["Modelo", "ROC-AUC (CV)", "ROC-AUC (prueba)", "PR-AUC", "KS"],
              ["Referencia trivial", "—", f"{t['dummy']['roc_auc']:.3f}", f"{t['dummy']['pr_auc']:.3f}", "0.000"],
              ["Baseline: Regresión Logística", f"{cv['base_mean']:.3f} ± {cv['base_std']:.3f}", f"{base['roc_auc']:.3f}", f"{base['pr_auc']:.3f}", f"{base['ks']:.3f}"],
              ["Principal: Gradient Boosting", f"{cv['main_mean']:.3f} ± {cv['main_std']:.3f}", f"{main['roc_auc']:.3f}", f"{main['pr_auc']:.3f}", f"{main['ks']:.3f}"]],
          0.5, 1.3, 7.3, [2.9, 1.5, 1.3, 0.9, 0.7], size=12, row_h=0.5)
    text(s, [
        f"Mejora sobre el baseline: {delta_auc:+.3f} de ROC-AUC" + (" (modesta, coherente con la literatura [3])." if delta_auc > 0 else " (el modelo complejo no supera al baseline; se discute en el informe)."),
        "En lenguaje de negocio: el modelo ordena a los solicitantes por riesgo mucho mejor que el azar (0.500) y permite concentrar la revisión en pocos casos.",
        f"Estabilidad: desviación entre pliegues = {cv['main_std']:.3f}.",
    ], 0.5, 3.6, 7.3, 3.4, size=14)
    picture(s, "09_curva_roc", 8.0, 1.2, 5.0, 5.6)
    footer(s, "Métrica principal: ROC-AUC. Resultados en el 20 % de prueba no usado para entrenar ni para elegir el umbral.")

    # 10 Interpretación -------------------------------------------------------
    s = new_slide(prs, "Interpretación: unas pocas variables concentran el poder predictivo")
    picture(s, "13_importancia_variables", 0.4, 1.2, 6.6, 5.6)
    drops = metrics.get("top_features_drop", [])
    rows = [["#", "Variable", "Caída de AUC"]] + [[str(i + 1), v, f"{drops[i]:.4f}" if i < len(drops) else ""] for i, v in enumerate(metrics["top_features"][:6])]
    table(s, rows, 7.3, 1.3, 5.6, [0.5, 3.6, 1.5], size=12, row_h=0.4)
    text(s, ["Qué significa: son las señales que el equipo de riesgo debe verificar con más rigor y vigilar en producción.",
             "Importancia por permutación: cuánto cae el ROC-AUC al barajar cada variable. No implica causalidad."],
         7.3, 4.3, 5.6, 2.6, size=13)
    footer(s, "Importancia por permutación en el conjunto de prueba (muestra de hasta 20,000 filas).")

    # 11 Propuesta ------------------------------------------------------------
    s = new_slide(prs, "Propuesta: aprobación escalonada por riesgo con un piloto controlado")
    text(s, [
        f"Acción||Puntuar cada solicitud con el modelo y tratar al {frac:.0%} más riesgoso con contraoferta (menor monto/plazo o más garantías) o rechazo.",
        "Tres vías||Riesgo alto → contraoferta/rechazo · Riesgo medio → verificación adicional de ingresos · Riesgo bajo → aprobación automática.",
        "Quién lo implementa||Riesgo de crédito de Home Credit, con la consultora para despliegue y monitoreo; TI para integrar el puntaje al flujo de solicitud.",
        "Proceso que cambia||De reglas fijas a decisión basada en puntaje, con revisión humana en los casos medios.",
        "Recursos||Un analista de datos, un propietario de política de riesgo, un entorno de despliegue y reportes mensuales.",
        "Por qué mejor que hoy||Ordena por riesgo con datos, es medible y reversible; no hacer nada deja pérdidas evitables.",
    ], 0.6, 1.3, 12.1, 5.4, size=18)
    footer(s, "Decisión final sujeta a validación con LGD y márgenes reales y a una revisión de equidad y cumplimiento.")

    # 12 Priorización ---------------------------------------------------------
    s = new_slide(prs, f"Priorización: revisar al {frac:.0%} de solicitantes captura el {pol['recall']:.0%} de los impagos")
    picture(s, "10_curva_captura", 0.3, 1.2, 6.4, 4.4)
    picture(s, "12_matriz_confusion", 6.8, 1.2, 4.6, 3.9)
    text(s, [
        f"Umbral: el {frac:.0%} con mayor puntaje (n = {pol['n_flagged']:,} en prueba), elegido con predicciones fuera de pliegue.",
        f"Precisión {pol['precision']:.1%} · Recall {pol['recall']:.1%} · Lift {pol['lift']:.1f}× · Buenos pagadores marcados: {pol['fp']:,}.",
        ins.get("decile", ""),
    ], 0.4, 5.55, 12.5, 1.5, size=12)
    footer(s, "Los falsos positivos son clientes legítimos marcados: por eso el umbral se decide por valor económico, no por exactitud.")

    # 13 Impacto cuantificado -------------------------------------------------
    s = new_slide(prs, "Impacto: la cifra depende de LGD, margen y realización; por eso se presentan tres escenarios")
    text(s, ["Valor neto = Σ(impagos marcados) Monto × LGD × Realización − Σ(buenos pagadores marcados) Monto × Margen"],
         0.5, 1.15, 7.6, 0.9, size=14, bullet=False, color=BLUE)
    rows = [["Escenario", "LGD", "Margen", "Realización", "Valor neto (prueba)", "Por 1.000 solicitudes"]]
    for k, v in scen.items():
        rows.append([k, f"{v['lgd']:.0%}", f"{v['margin']:.0%}", f"{v['realization']:.0%}", money(v["net_value"]), money(v["per_1000_applications"])])
    table(s, rows, 0.5, 2.1, 7.6, [1.5, 0.8, 0.9, 1.1, 1.8, 1.5], size=12, row_h=0.45)
    text(s, [
        verdict,
        f"Margen de equilibrio (Base): la política deja de crear valor si el margen neto supera {imp['break_even_margin']:.1%} del monto.",
        f"Extrapolado a las {d['n_rows']:,} solicitudes (Base): {money(scen['Base']['scaled_to_full_dataset'])} u.m.",
        "Supuestos propios (no vienen de los datos): validar con finanzas/riesgo de Home Credit. Moneda: la del dataset (no especificada).",
    ], 0.5, 4.3, 7.6, 2.7, size=12)
    picture(s, "15_sensibilidad_escenarios", 8.3, 1.2, 4.7, 3.0)
    picture(s, "14_valor_vs_umbral", 8.3, 4.2, 4.7, 2.9)
    footer(s, "u.m. = unidades monetarias del dataset. Realización = % de la pérdida evitada que se materializa en producción.")

    # 14 Plan y riesgos -------------------------------------------------------
    s = new_slide(prs, "Plan: piloto de 3 meses, indicadores claros y límites reconocidos")
    text(s, [
        "Piloto (mes 1–3)||Aplicar el puntaje en un canal o región con grupo de control (A/B).",
        "Indicadores||Tasa de impago, tasa de aprobación, margen, pérdida evitada vs. proyectada, estabilidad del puntaje (PSI).",
        "Siguiente paso||Incorporar tablas de buró e historial (bureau, previous_application) y recalibrar con LGD/margen reales.",
        "Riesgos||Deriva del modelo; sesgo de selección (sólo vemos a los aprobados); dependencia de puntajes externos; supuestos económicos.",
        "Equidad y cumplimiento||Auditoría de equidad (edad y variables correlacionadas con atributos protegidos) antes de operar.",
        "Limitaciones de datos||Sin fechas: no se mide estabilidad temporal; correlación ≠ causalidad.",
    ], 0.6, 1.3, 12.1, 5.4, size=18)
    footer(s, "Wang & Perkins (2019) advierten de que la ventaja del ML decae con el tiempo: monitoreo continuo.")

    # 15 Referencias ----------------------------------------------------------
    s = new_slide(prs, "Referencias")
    text(s, [
        "[1] World Bank (2025). The Global Findex Database 2025 / press release 16-07-2025. worldbank.org/globalfindex",
        "[2] Home Credit (s.f.). About us. homecredit.net/about-us/",
        "[3] Wang, J. C. & Perkins, C. B. (2019). How Magic a Bullet Is Machine Learning for Credit Analysis? FRB Boston WP 19-16.",
        "[4] Home Credit Group / Kaggle (2018). Home Credit Default Risk (datos y descripción de columnas). kaggle.com/c/home-credit-default-risk",
        "[5] Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12.",
        "[6] IA generativa: Claude (Anthropic) usado como asistente de programación y estructura; ver references/references.md.",
        "Lista completa con fecha de consulta y uso: references/references.md",
    ], 0.6, 1.3, 12.1, 5.4, size=14, bullet=False)

    assert len(prs.slides) <= 15, "La presentación no puede superar 15 diapositivas"
    return prs


README_START, README_END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def update_readme(metrics: dict) -> None:
    """Rellena el bloque de resultados del README con las cifras reales (entre marcadores)."""
    path = os.environ.get("HC_README_PATH", str(cfg.ROOT / "README.md"))
    if not os.path.exists(path):
        return
    txt = open(path, encoding="utf-8").read()
    if README_START not in txt:
        return
    d, cv, t, pol, imp = metrics["data"], metrics["cv"], metrics["test"], metrics["policy"], metrics["impact"]
    sc = imp["scenarios"]
    block = "\n".join([
        README_START,
        f"- **Datos:** {d['n_rows']:,} solicitudes, {d['n_cols']} columnas; tasa de impago {d['target_rate']:.1%}.",
        f"- **Modelo principal:** Gradient Boosting (`HistGradientBoostingClassifier`) · **Métrica:** ROC-AUC · "
        f"**Score en prueba:** {t['main']['roc_auc']:.3f} (CV {cv['main_mean']:.3f} ± {cv['main_std']:.3f}) · PR-AUC {t['main']['pr_auc']:.3f} · KS {t['main']['ks']:.3f}.",
        f"- **Baseline (regresión logística):** ROC-AUC {t['baseline']['roc_auc']:.3f} en prueba. Referencia trivial: 0.500.",
        f"- **Variables más importantes:** {', '.join(metrics['top_features'][:5])}.",
        f"- **Umbral propuesto:** marcar al {pol['fraction']:.0%} más riesgoso → captura {pol['recall']:.1%} de los impagos (lift {pol['lift']:.1f}×).",
        "- **Impacto (valor neto en prueba, unidades monetarias del dataset; supuestos en `src/config.py`):** "
        + " · ".join(f"{k}: {v['net_value']:,.0f}" for k, v in sc.items()) + ".",
        README_END,
    ])
    head, rest = txt.split(README_START, 1)
    _, tail = rest.split(README_END, 1)
    open(path, "w", encoding="utf-8").write(head + block + tail)
    print("README actualizado con los resultados reales.")


def main():
    cfg.ensure_dirs()
    mpath = cfg.RES_DIR / "metrics.json"
    if not mpath.exists():
        raise SystemExit("Falta outputs/model_results/metrics.json: ejecuta primero el notebook o `python -m src.pipeline`.")
    metrics = json.loads(mpath.read_text(encoding="utf-8"))
    prs = build(metrics)
    update_readme(metrics)
    pptx_path = cfg.SLIDES_DIR / "final_presentation.pptx"
    prs.save(pptx_path)
    print(f"Escrito {pptx_path} ({len(prs.slides)} diapositivas)")
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(cfg.SLIDES_DIR), str(pptx_path)],
                       check=False, capture_output=True)
        print("PDF:", cfg.SLIDES_DIR / "final_presentation.pdf")
    else:
        print("LibreOffice no encontrado: abre el .pptx en PowerPoint y exporta a PDF (Archivo > Exportar).")


if __name__ == "__main__":
    main()
