# Datos

## Dataset
**Home Credit Default Risk** — competición de Kaggle publicada por Home Credit Group (datos de solicitudes de crédito).

## Fuente y descarga
- Página de la competición: https://www.kaggle.com/competitions/home-credit-default-risk (requiere cuenta de Kaggle y aceptar las reglas).
- Con la CLI de Kaggle:
  ```bash
  kaggle competitions download -c home-credit-default-risk -f application_train.csv
  ```
  o descarga manual desde la pestaña *Data*.
- Descomprime y coloca el archivo en **`data/raw/application_train.csv`** (esa carpeta está en `.gitignore`: los datos no se suben a GitHub).

## Estructura esperada
| Archivo | Uso en este proyecto |
|---|---|
| `data/raw/application_train.csv` | **Obligatorio.** Una fila por solicitud; columna objetivo `TARGET` (1 = dificultades de pago); ~120 columnas |

Columnas que usa el código (entre otras): `SK_ID_CURR`, `TARGET`, `NAME_CONTRACT_TYPE`, `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`, `DAYS_BIRTH`, `DAYS_EMPLOYED`, `NAME_INCOME_TYPE`, `NAME_EDUCATION_TYPE`, `EXT_SOURCE_1/2/3`. El código tolera que falten columnas opcionales.

Los demás archivos de la competición (`bureau.csv`, `previous_application.csv`, …) no se usan en esta versión (ver Limitaciones del README principal).

## Privacidad
Los datos son anonimizados y se distribuyen bajo las reglas de la competición de Kaggle. **No subas los datos ni claves de API al repositorio.** La moneda del dataset no está especificada; por eso los resultados económicos se expresan en «unidades monetarias del dataset».

## Pruebas sin datos reales
`tools/make_synthetic_data.py` genera un CSV **sintético** sólo para probar que el código corre. Sus cifras no son reales y no deben usarse en la presentación.
