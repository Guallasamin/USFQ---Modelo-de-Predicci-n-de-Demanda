# Predictor de Demanda de Mercado por Provincia y Mes — Plan y memoria del proyecto

> Tesis de **Maestría en Ciencia de Datos**. Documento de resumen integral: describe
> a detalle todo lo que hace el proyecto, de la fuente de datos al modelo evaluado.
> Notebook principal: `notebooks/01_modelo_demanda.ipynb`.

---

## 1. Objetivo

Construir un **predictor de demanda de mercado por provincia y mes** para Ecuador.
La demanda se mide con las **ventas declaradas al SRI (Formulario 104)** y se predice
en términos **reales** (deflactados por IPC) y en escala **logarítmica**, combinando
varias fuentes como contexto: crédito/depósitos/morosidad de la banca privada **a nivel
provincial**, indicadores laborales (ENEMDU) y luces nocturnas satelitales (VIIRS).

El problema es de **predicción** (no de identificación causal); la teoría económica se
usa para **justificar por qué entra cada variable**.

### 1.1 Definiciones operativas
- **Demanda (target)** = `y = log1p(ventas_real)`, donde
  `ventas_real = (ventas 411 + 413) / (IPC/100)`. Grano: **provincia × rama CIIU × mes**.
- **Contexto bancario provincial** = cartera (colocaciones) por destino, morosidad y
  depósitos (captaciones), por provincia y mes.
- **Covariables laborales** = 10 tasas del mercado laboral por provincia (anual).
- **Actividad económica satelital** = radiancia nocturna media por provincia y mes (VIIRS).

### 1.2 Ventana temporal
- Se **excluye 2020 de raíz** (la cuarentena COVID distorsiona ventas y morosidad).
- La tabla final de modelado va de **2022-01 a 2026-03**: 2021 se pierde porque los
  rezagos a 12 meses (`lag12`) necesitan 2020 (ya excluido) y el laboral no tiene
  ENEMDU 2020.

---

## 2. Fuentes de datos y archivos generados

| Fuente | ETL (`src/`) | Salida (`data/`) | Rol | Granularidad |
|---|---|---|---|---|
| **SRI F104** (ventas) | `extract.py` | `f104_ventas_mensual` | **Demanda / target** | provincia × mes × actividad CIIU |
| **Banca privada CapCol** | `extract_capcol_provincial.py` | `capcol_provincial_mensual` | **Crédito/mora/depósitos** | **provincia × mes** |
| **IPC** (INEC) | `extract_ipc.py` | `ipc_mensual` | Deflactor | nacional × mes |
| **ENEMDU laboral** | `extract_enemdu.py` | `enemdu_laboral_provincia` | Covariables laborales | provincia × año |
| **VIIRS** (luces) | `extract_viirs_gee.py` | `viirs_provincia_mensual` | Actividad satelital | provincia × mes |
| **Tabla consolidada** | notebook (consolidación) | `panel_modelable` | **Dataset de modelado** | provincia × rama × mes |

> **Reemplazo clave:** el balance bancario nacional viejo (`bancos_balance_mensual`,
> banco × mes) se sustituyó por **CapCol provincial**, que da mejor granularidad
> (provincia, que es el grano del problema).
>
> **Fuera de alcance:** Supercías (estados financieros) y Google Trends **no se usan** en
> este proyecto. El modelo se basa en las 5 fuentes de la tabla (F104, CapCol, IPC, ENEMDU,
> VIIRS).

### 2.1 ETL CapCol provincial (`extract_capcol_provincial.py`)
Lee Excel descargados a mano en `bancos/<anio>/{Cartera,Depositos}/*.xlsx` (hoja `BASE`
plana, banco × cantón). Cartera = 5 archivos/año por destino (consumo, productivo,
vivienda, microcrédito, educativo); Depósitos = 1 archivo/año. **Usa los totales ya
dados** (`TOTAL SALDO` en cartera, `SALDO` en depósitos), **no reconstruye totales** de
sus partes, y consolida por provincia. Salida larga:
`periodo, provincia, metrica, valor_usd` con `metrica ∈ {cartera_<destino>, cartera_total,
mora_<destino>, mora_total, deposito_total}`.

**Validación de cuadre:**
- Interno: `TOTAL SALDO == POR VENCER + NO DEVENGA + VENCIDA` (0 descuadres en 30 archivos).
- Externo: vs balance nacional viejo, cartera ×1.07 (capcol es **bruta**, la cuenta 14 es
  neta de provisiones) y depósitos ×0.99.
- Provincias: 25/25 alineadas con ventas (remap `CAÑAR`, `ND`).

---

## 3. Marco teórico (justificación de las features)

- **Canal del crédito / acelerador financiero** (Bernanke–Gertler–Gilchrist 1999;
  Jordà–Schularick–Taylor 2013) → el crédito real **antecede** al gasto: cartera y
  depósitos rezagados como *leading indicators*.
- **Demanda agregada / ingreso** → empleo, informalidad y subempleo (ENEMDU) como
  determinantes de la capacidad de gasto provincial.
- **Actividad económica observada** → las luces nocturnas (VIIRS) son un proxy físico
  reconocido del PIB/actividad local.
- **Riesgo de crédito** → la morosidad por destino aporta el estado del ciclo crediticio.

---

## 4. Pipeline metodológico (lo que hace el notebook, paso a paso)

El notebook está organizado **por variable**: cada bloque hace su EDA, crea sus features
y aplica su preprocesado, y al final todo se consolida en una sola tabla.

### 4.1 Esquema por bloque (se repite para cada variable)
1. **Carga + granularidad** (mostrar el grano real de la fuente).
2. **EDA**: descriptivos (mín/máx/promedios), distribución (nivel vs log), comportamiento
   temporal (tendencia/estacionalidad), heterogeneidad por provincia, relación con el target.
3. **Checklist EDA (4.1–4.4)**: balance, normalización, estacionalidad, skewness.
4. **Creación de features** (anti-fuga: solo información rezagada).
5. **Preprocesado en el bloque**: `StandardScaler` (numéricas) + `OneHotEncoder`
   (categóricas), ajustados **solo con train** (`anio ≤ 2024`) para no filtrar el hold-out.

### 4.2 Bloque Ventas (target)
- `y = log1p(ventas_real)`. El **log** corrige el sesgo extremo (skew +13.6 → −1.5).
- **Estacionalidad** clara (pico diciembre, amplitud 0.20) → se modela con `mes` (one-hot)
  y `y_lag12`, no desestacionalizando el target (un modelo de árboles la aprende).
- Features: `y_lag12, y_lag13, y_lag14, y_roll12_mean, y_roll12_std, trend`.

### 4.3 Bloque Bancos provincial (CapCol)
- Cartera, mora y depósitos por provincia. Cartera/depósitos: **tendencia fuerte
  (corr 0.99), sin estacionalidad**.
- **Morosidad** = `(vencida + no devenga) / saldo total` (fórmula oficial; coincide con la
  columna `MOROSIDAD` del archivo). Detectamos un **quiebre en 2023** (reclasificación
  regulatoria post-alivio COVID, +0.9 pp) → no se altera el cálculo, se añade el **control
  `quiebre_credito_lag12`** (=1 desde 2024-01, alineado al lag-12).
- Features (real + log + lag-12): `f_logcartera_{total,consumo,productivo,vivienda,
  microcredito,educativo}_lag12`, `f_morosidad_{...}_lag12`, `f_logdeposito_total_lag12`,
  `quiebre_credito_lag12`.

### 4.4 Bloque Laboral (ENEMDU)
- Granularidad **anual** (provincia × año), 10 indicadores, sin 2020 ni 2026.
- Tasas acotadas (sin log). Features: las 10 con **lag-1 año** (`anio_join = anio + 1`).
- Caveat: con lag-1, 2021 quedaría sin laboral (no hay ENEMDU 2020) — resuelto al iniciar
  el panel en 2022.

### 4.5 Bloque VIIRS (luces nocturnas)
- provincia × mes, 24 provincias (falta `ND`). **Tiene estacionalidad (0.19) pero no
  tendencia (corr 0.02)** — contraste con bancos.
- Sesgo 1.83 → 0.70 con log. Features anti-fuga: `f_log_viirs_lag1`,
  `f_log_viirs_ma12_lag1` (media móvil 12m terminada en t−1), `f_viirs_yoy_lag1`.

### 4.6 Consolidación — tabla maestra (`panel_modelable.parquet`)
Une todo sobre el grano del target (`provincia × rama × mes`):
- Ventas (lags/rollings/trend) ya en `target`.
- Bancos por `provincia × periodo`; VIIRS por `provincia × periodo`; Laboral por
  `provincia × anio` (lag-1).
- **Resultado:** **25.900 filas × ~40 columnas**, **2022-01 → 2026-03**, 25 provincias ×
  21 ramas, **33 features**. Cobertura: ventas 100%, bancos 99%, VIIRS 97%, laboral 97%.

### 4.7 Feature selection (tipo *filter*)
- **Método:** `VarianceThreshold` (quita constantes) + **`mutual_info_regression`** (MI).
- **Justificación:** es un filtro (no wrapper ni embedded). Se elige **MI sobre F-test/
  Pearson** porque las relaciones son **no lineales** y el modelo es de árboles; la MI
  capta cualquier dependencia. Evidencia: `f_particip_bruta_lag1` tiene F≈1 (sin señal
  lineal) pero MI=0.46. Se calcula **solo con train** (anti-fuga).
- **Resultado:** las 29 features sustantivas pasan (MI > 0.05); se conservan por diseño los
  2 controles (`trend`, `quiebre`) y las 3 categóricas (`provincia, rama, mes`).
  `ALL_FEATURES = 34`.

### 4.8 Pipeline de sklearn
Un único `Pipeline` con `ColumnTransformer`:
- num → `SimpleImputer(median)` → `StandardScaler`
- cat → `SimpleImputer(most_frequent)` → `OneHotEncoder`
- → `LGBMRegressor`

Se reutiliza en tuning, curvas, comparación y ajuste final. **El preprocesado va dentro
del pipeline → se reajusta en cada fold (sin fuga).**

### 4.9 Optimización de hiperparámetros
- **Método:** `RandomizedSearchCV` (20 combinaciones) + `RepeatedKFold(3×2)`, scoring
  `neg_MAE`. Simple y barato (sin nested CV ni Optuna).
- **Mejor MAE (CV): 0.4019** (log). Hiperparámetros: `n_estimators=800, num_leaves=63,
  learning_rate=0.05, max_depth=10, min_child_samples=20, subsample=1.0,
  colsample_bytree=1.0`.
- **Gráfica de optimización** de `num_leaves` (óptimo en 63) y **curva de aprendizaje**
  (la CV sigue bajando con más datos → más datos ayudarían).

### 4.10 Comparación estadística de dos técnicas
- **LightGBM optimizado vs Ridge** (lineal), misma `RepeatedKFold(5×2)`, MAE por fold
  pareados. **Test de Wilcoxon** de rangos signados (no paramétrico; robusto con pocos
  folds y particiones solapadas, frente al t-test).
- **Resultado:** LGBM 0.3895 ± 0.017 vs Ridge 0.5786 ± 0.020; **Wilcoxon p = 0.00098** →
  LightGBM significativamente mejor.

### 4.11 Visualización t-SNE
Proyección 2D **solo de las features numéricas escaladas** (se excluyen las one-hot, que
eran ~65% del espacio y fragmentaban el mapa), coloreada por cuartil del target.

### 4.12 Evaluación final — hold-out 2025
Se entrena el modelo óptimo en `anio ≤ 2024` y se evalúa en **2025** (hold-out temporal),
comparando contra un **baseline naive estacional** (`y_lag12`) con MAE/MAPE en USD y MASE.

---

## 5. Catálogo de features (33)

| Grupo | Features |
|---|---|
| Ventas (autoregresivas) | `y_lag12, y_lag13, y_lag14, y_roll12_mean, y_roll12_std` |
| Calendario / tendencia | `trend`, `mes` (one-hot) |
| Bancos — cartera (real, log, lag-12) | `f_logcartera_{total,consumo,productivo,vivienda,microcredito,educativo}_lag12` |
| Bancos — morosidad (lag-12) | `f_morosidad_{total,consumo,productivo,vivienda,microcredito,educativo}_lag12` |
| Bancos — depósitos | `f_logdeposito_total_lag12` |
| Control de régimen | `quiebre_credito_lag12` |
| VIIRS | `f_log_viirs_lag1, f_log_viirs_ma12_lag1, f_viirs_yoy_lag1` |
| Laboral (lag-1 año) | `f_{empleo_adecuado, informal, desempleo, subempleo, empleo_bruto, empleo_global, empleo_no_remun, otro_empleo_no_pleno, particip_bruta, particip_global}_lag1` |
| Categóricas | `provincia, rama, mes` |

---

## 6. Resultados obtenidos

- **Correlación con `log(ventas)`** (provincia × mes): cartera **0.96**, depósitos **0.95**,
  VIIRS **0.64**, empleo adecuado **0.60**, informalidad **−0.48**.
- **Optimización (CV):** mejor MAE **0.40** (log).
- **Comparación:** LightGBM **significativamente mejor** que Ridge (Wilcoxon p = 0.001).
- **Hold-out 2025:** evaluado contra naive estacional (MAE/MAPE en USD, MASE en log).

---

## 7. Decisiones metodológicas clave

1. **Real, no nominal:** target y features bancarias deflactadas por IPC.
2. **Log:** corrige el sesgo fuerte de ventas, cartera, depósitos y VIIRS (la morosidad,
   al ser %, no se loguea).
3. **Anti-fuga sistemático:** todas las features usan solo información rezagada
   (lag-12 bancos/ventas, lag-1 laboral, lag-1/MA-12 VIIRS); el preprocesado se ajusta solo
   en train; el scaler/encoder van dentro del pipeline (se reajustan por fold).
4. **2020 fuera, panel desde 2022.**
5. **Quiebre 2023:** no se altera el cálculo de morosidad; se añade un control 0/1.
6. **Datos agregados:** se habla de "celdas provincia × actividad", no de empresas.

---

## 8. Pendientes / próximos pasos

- Limpiar el bloque huérfano **Chronos** (usa embeddings `emb_*` que ya no están en el panel).
- Redactar **conclusiones y limitaciones** a partir del hold-out 2025.
