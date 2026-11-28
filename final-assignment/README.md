# Final Assignment — GCI World 2026 September

**Aprobar mejor, perder menos: un modelo de riesgo de crédito para priorizar solicitudes en Home Credit**

## Business problem
Home Credit ofrece crédito al consumo a personas con poco o ningún historial crediticio. En ese segmento, aprobar a quien no pagará destruye capital y rechazar a quien sí pagaría destruye ingresos. Hoy la priorización del riesgo no es sistemática; el cliente necesita decidir **a quién aprobar, a quién verificar y a quién contraofertar o rechazar**.

## Objective
Construir un modelo que ordene a los solicitantes por su probabilidad de impago (`TARGET`) y convertirlo en una política de decisión con impacto económico cuantificado frente a «aprobar a todos».

## Main findings
Las cifras de esta sección se **rellenan automáticamente** con los resultados reales al ejecutar `python -m src.make_slides` (o la última celda del notebook seguida de ese comando).

<!-- RESULTS:START -->
*(Pendiente de ejecutar el pipeline con los datos reales; ver «How to run».)*
<!-- RESULTS:END -->

## Business proposal
**Aprobación escalonada por riesgo:** (1) riesgo alto → contraoferta (menor monto/plazo o más garantías) o rechazo; (2) riesgo medio → aprobación con verificación adicional de ingresos; (3) riesgo bajo → aprobación automática. Implementación: equipo de riesgo de crédito de Home Credit con apoyo de la consultora, mediante un **piloto A/B de 3 meses** que mida tasa de impago, aprobación y margen.

## Expected impact
Valor neto frente a aprobar a todos:

`Valor neto = Σ(impagos marcados) Monto × LGD × Realización − Σ(buenos pagadores marcados) Monto × Margen`

LGD, margen y realización son **supuestos declarados** (no vienen de los datos) con tres escenarios (conservador, base, optimista) definidos en [`src/config.py`](src/config.py). Deben validarse con finanzas/riesgo de Home Credit. Se reporta además el margen de equilibrio.

## Repository structure
```
final-assignment/
├── README.md
├── slides/                 # final_presentation.pptx y .pdf (≤ 15 diapositivas), generadas desde los resultados
├── notebooks/
│   └── final_assignment.ipynb   # EDA, modelo, evaluación, impacto (ejecutable de principio a fin)
├── references/references.md     # fuentes, fecha de consulta y uso; declaración de uso de IA
├── data/README.md               # fuente, descarga, estructura esperada (los datos no se suben)
├── src/                         # config, preprocessing, modeling, business, visualization, pipeline, make_slides
├── tools/                       # build_notebook.py y generador de datos sintéticos (sólo para pruebas)
├── outputs/{figures,tables,model_results}
├── requirements.txt · environment.yml · .gitignore
```

## How to run
1. Descarga `application_train.csv` (ver `data/README.md`) y colócalo en `data/raw/`.
2. Crea el entorno e instala dependencias (ver «Environment»).
3. Abre `notebooks/final_assignment.ipynb` y elige **Kernel ▸ Restart & Run All**.
4. Genera la presentación y completa el README con las cifras reales:
   ```bash
   python -m src.make_slides
   ```
   Alternativa sin notebook: `python -m src.pipeline` y luego `python -m src.make_slides`.
5. Para una prueba rápida, usa 3 pliegues de validación cruzada:
   - macOS/Linux: `HC_CV_FOLDS=3 python -m src.pipeline`
   - Windows (PowerShell): `$env:HC_CV_FOLDS=3; python -m src.pipeline`

> El PDF se crea automáticamente si LibreOffice está instalado; si no, abre `slides/final_presentation.pptx` en PowerPoint y exporta a PDF.
> Pon tu nombre completo en la portada: `HC_STUDENT_NAME="Nombre Apellido" python -m src.make_slides`.

## Environment
Python 3.10+ (probado con 3.13). Dependencias en `requirements.txt` (pandas, numpy, scikit-learn, matplotlib, seaborn, python-pptx, Pillow, jupyter). Semilla fija: `SEED = 42`. Rutas relativas a la raíz del repositorio.

## Data
Competición Kaggle *Home Credit Default Risk* (`application_train.csv`). No se incluyen datos en el repositorio. Instrucciones en [`data/README.md`](data/README.md).

## Model
- **Modelo principal:** Gradient Boosting (`HistGradientBoostingClassifier`, scikit-learn).
- **Baseline:** regresión logística + referencia trivial (tasa base).
- **Métrica principal:** ROC-AUC (apoyo: PR-AUC, KS, captura por decil, matriz de confusión).
- **Validación:** partición estratificada 80/20 + validación cruzada estratificada; umbral elegido con predicciones fuera de pliegue (sin usar la prueba).

## Limitations
- Supuestos económicos (LGD, margen, realización) externos a los datos.
- Sin fecha de solicitud: no se evalúa estabilidad temporal ni deriva.
- Sesgo de selección: sólo se observa el desenlace de solicitantes aprobados.
- Se excluye `CODE_GENDER`, pero edad y otras variables pueden correlacionar con atributos protegidos: se requiere auditoría de equidad y cumplimiento antes de operar.
- Dependencia de puntajes externos (`EXT_SOURCE_*`) con muchos nulos.
- Sólo se usa `application_train.csv`; las tablas de buró e historial son una mejora natural.
- Correlación no implica causalidad.

## References
Lista completa en [`references/references.md`](references/references.md).

## Submission note
Entregar por Omnicampus, **todos juntos en cada envío**: `slides/final_presentation.pdf` (y `.pptx`), `notebooks/final_assignment.ipynb` y `references/references.md`, junto con el enlace al repositorio. Si se reenvía, adjuntar nuevamente todos los archivos.
