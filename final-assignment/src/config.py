"""Configuración central del proyecto (rutas relativas, semilla y parámetros).

Todas las rutas se calculan respecto a la raíz del repositorio, de modo que el
proyecto funciona en cualquier computadora. Se pueden sobrescribir con variables
de entorno (útil para pruebas o para cambiar la carpeta de datos).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("HC_DATA_DIR", ROOT / "data" / "raw"))
OUT_DIR = Path(os.environ.get("HC_OUTPUT_DIR", ROOT / "outputs"))
SLIDES_DIR = Path(os.environ.get("HC_SLIDES_DIR", ROOT / "slides"))

FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
RES_DIR = OUT_DIR / "model_results"

# Reproducibilidad
SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = int(os.environ.get("HC_CV_FOLDS", 5))

# Columnas especiales
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"
# CODE_GENDER se excluye del modelo por ser un atributo protegido (ver README, Limitaciones)
EXCLUDED_FEATURES = [ID_COL, TARGET, "CODE_GENDER"]

# Paleta coherente en todos los gráficos
COLOR_OK = "#2E86AB"      # préstamo pagado (TARGET = 0)
COLOR_DEFAULT = "#D1495B"  # impago (TARGET = 1)
COLOR_NEUTRAL = "#6B7280"
COLOR_ACCENT = "#EDAE49"

# Supuestos económicos DECLARADOS (no provienen de los datos; ver README y diapositiva 13).
# lgd: pérdida dada el impago, como % del monto del crédito.
# margin: margen neto esperado de un préstamo que sí se paga, como % del monto del crédito.
# realization: % de la pérdida evitada en el modelo que realmente se materializa en producción
#              (descuenta deriva del modelo, rechazo de buenos pagadores por reglas, etc.).
SCENARIOS = {
    "Conservador": {"lgd": 0.45, "margin": 0.10, "realization": 0.60},
    "Base": {"lgd": 0.60, "margin": 0.15, "realization": 0.80},
    "Optimista": {"lgd": 0.75, "margin": 0.20, "realization": 1.00},
}


def ensure_dirs() -> None:
    for d in (FIG_DIR, TAB_DIR, RES_DIR, SLIDES_DIR):
        d.mkdir(parents=True, exist_ok=True)
