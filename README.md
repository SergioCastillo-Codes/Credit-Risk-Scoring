# 💳 Credit Risk Scoring — Predicción de Cliente Bueno/Malo

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas&logoColor=white)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?logo=scikitlearn&logoColor=white)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-red)
![Status](https://img.shields.io/badge/Status-Completado-brightgreen)

---

## 📌 Resumen

Este proyecto aborda un reto real de riesgo crediticio que enfrentan las instituciones financieras: predecir si un solicitante de tarjeta de crédito será un cliente **"bueno"** o **"malo"**, utilizando datos demográficos y de solicitud. A diferencia de tareas típicas de clasificación en Kaggle, **este dataset no proporciona una etiqueta objetivo predefinida** — tuvo que construirse a partir del historial de pagos crudo mediante un enfoque de **vintage analysis**, práctica estándar en la industria de riesgo crediticio.

Este proyecto se desarrolló como parte de un portafolio personal de ciencia de datos, con el objetivo de demostrar habilidades de modelado de riesgo crediticio de principio a fin: planteamiento del problema de negocio, construcción de la etiqueta, análisis exploratorio, manejo de desbalance extremo de clases, comparación de modelos, e interpretación de resultados orientada a negocio.

## 🗂️ Fuente de Datos

Dataset: [Credit Card Approval Prediction](https://www.kaggle.com/datasets/rikdifos/credit-card-approval-prediction) — Kaggle, usuario `rikdifos`.

El dataset consta de dos tablas unidas por el `ID` del cliente:

| Archivo | Descripción |
|---------|-------------|
| `application_record.csv` | Datos demográficos y socioeconómicos por cliente (438,557 filas): género, ingreso, educación, estado civil, tipo de vivienda, información laboral, etc. |
| `credit_record.csv` | Historial de crédito mensual por cliente (1,048,575 filas): mes relativo a la extracción de datos, y estatus de pago (al día, días de atraso, pagado, sin préstamo ese mes). |

> ⚠️ **Nota:** los archivos CSV originales no se incluyen en este repositorio (ver `.gitignore`) por su tamaño. Descárgalos directamente desde la [página del dataset en Kaggle](https://www.kaggle.com/datasets/rikdifos/credit-card-approval-prediction) y colócalos en la carpeta raíz del proyecto para reproducir el notebook.

## 🎯 Problema de Negocio e Hipótesis Iniciales

Antes de escribir cualquier línea de código, el proyecto partió de la misma pregunta que se haría un equipo real de riesgo crediticio:

> *"Dado lo que sabemos de un solicitante, ¿podemos anticipar si es probable que caiga en incumplimiento de pago en el futuro?"*

**Hipótesis iniciales:**
- Los indicadores de estabilidad financiera (ingreso, antigüedad laboral) probablemente serían los predictores más fuertes del riesgo crediticio.
- Las variables puramente demográficas (educación, estado civil, tipo de vivienda) podrían tener un poder predictivo secundario comparadas con variables financieras/laborales.
- Dada la dificultad conocida de este dataset en la industria, el desbalance de clases sería probablemente severo, requiriendo estrategias específicas de manejo más allá de un simple train/test split.

## ❓ Preguntas Clave Abordadas

| Pregunta | Respuesta |
|----------|-----------|
| ¿Cómo definimos cliente "bueno" vs. "malo" sin una etiqueta dada? | Vintage analysis: se etiqueta como "malo" a cualquier cliente que haya alcanzado 60+ días de atraso (STATUS 2–5) en algún mes de su historial. |
| ¿Qué tan confiable es el campo `ID` como llave de unión? | Se encontraron 47 IDs en `application_record.csv` que colisionan entre clientes *distintos* (confirmado por atributos inmutables inconsistentes como el género). Se resolvieron conservando la primera ocurrencia, documentado como limitación de los datos. |
| ¿Cuántos clientes realmente se pueden usar para modelar? | Solo 36,457 de 438,510 solicitantes únicos (~8.3%) tienen historial de crédito coincidente — el resto no se puede etiquetar y fue excluido. |
| ¿Qué tan severo es el desbalance de clases? | Extremadamente severo: solo el **1.69%** de los clientes etiquetados son "malos" (616 de 36,457). |
| ¿Un modelo lineal simple captura el patrón de riesgo? | No — Logistic Regression obtuvo un desempeño cercano al azar (AUC-ROC 0.566), mostrando que las variables demográficas por sí solas tienen poca separabilidad lineal. |
| ¿Un modelo no lineal mejora los resultados? | Sí — Random Forest mejoró el AUC-ROC a 0.656, y redujo drásticamente los falsos positivos comparado con el baseline lineal. |
| ¿El oversampling (SMOTE) supera al ajuste de pesos de clase? | No — en este caso, SMOTE (AUC-ROC 0.613) tuvo un desempeño inferior a `class_weight='balanced'` (AUC-ROC 0.656), probablemente debido al número tan reducido de casos reales de la clase minoritaria disponibles para interpolar. |
| ¿Qué threshold de decisión se debe usar? | Depende del apetito de riesgo del negocio — ver la sección de Resultados para una tabla completa de trade-off precision/recall entre distintos thresholds. |
| ¿Qué variables importan más? | Antigüedad laboral, ingreso y edad dominan la importancia de variables, consistente con la intuición real de riesgo crediticio. |

## 🛠️ Herramientas Utilizadas y Por Qué

| Herramienta | Propósito |
|-------------|-----------|
| **Python 3.13** | Lenguaje base para todo el análisis. |
| **Pandas / NumPy** | Carga, limpieza, unión y feature engineering de datos a través de dos tablas grandes (más de 1M de filas). |
| **Matplotlib / Seaborn** | Visualizaciones exploratorias y curvas de trade-off precision-recall. |
| **Scikit-learn** | `train_test_split` con estratificación (crítico dado el desbalance severo), `LogisticRegression` y `RandomForestClassifier` como modelos comparados, `StandardScaler` para el baseline lineal, y métricas de evaluación (`classification_report`, `roc_auc_score`, `confusion_matrix`, `precision_recall_curve`). |
| **imbalanced-learn (SMOTE)** | Para probar oversampling como estrategia alternativa a `class_weight='balanced'` en el manejo de la clase minoritaria del 1.69%. |
| **Jupyter Notebook (VS Code)** | Desarrollo interactivo paso a paso, con razonamiento documentado en markdown en cada etapa. |

## 🔍 Metodología

1. **Overview Inicial de Datos** — estructura, tipos y revisión de nulos en ambas tablas.
2. **Análisis Exploratorio** — unicidad de IDs, traslape entre tablas, distribución de `STATUS`, y el problema del valor centinela en `DAYS_EMPLOYED` (365243 = placeholder de desempleado/pensionado).
3. **Construcción de la Variable Objetivo (Vintage Analysis)** — etiquetado de clientes como "malos" si alguna vez alcanzaron 60+ días de atraso.
4. **Unión de Datos y Feature Engineering** — conversión de edad y antigüedad laboral, flag de desempleo, manejo de ocupación faltante, eliminación de columnas redundantes.
5. **Preprocesamiento** — encoding de categóricas (mapeo binario + one-hot encoding), train/test split estratificado.
6. **Modelado** — baseline de Logistic Regression, Random Forest con ajuste de pesos de clase, threshold tuning, y Random Forest + SMOTE como cuarta estrategia.
7. **Importancia de Variables e Interpretación de Negocio** — identificación de los predictores más fuertes y traducción de resultados a decisiones de gestión de riesgo.

## 📊 Resultados

**Desempeño en la clase "Mala" (clase minoritaria):**

| Modelo | Precision | Recall | F1-score | AUC-ROC | Falsos Positivos | Falsos Negativos |
|--------|-----------|--------|----------|---------|-------------------|-------------------|
| Logistic Regression (baseline) | 0.02 | 0.48 | 0.04 | 0.566 | 2,724 | 64 |
| Random Forest (class_weight, threshold=0.50) | 0.10 | 0.28 | 0.15 | **0.656** | 310 | 89 |
| Random Forest (threshold=0.55) | 0.15 | 0.17 | 0.16 | 0.656 | 120 | 102 |
| Random Forest (threshold=0.35) | 0.02 | 0.74 | 0.04 | 0.656 | 4,273 | 32 |
| Random Forest + SMOTE | 0.06 | 0.15 | 0.08 | 0.613 | 297 | 105 |

**Variables más predictivas:** Antigüedad laboral (`YEARS_EMPLOYED`), ingreso total (`AMT_INCOME_TOTAL`) y edad (`AGE`) — juntas representan la mayor parte del poder de decisión del modelo.

## 💡 Conclusiones y Recomendaciones de Negocio

- **Random Forest con `class_weight='balanced'`** fue seleccionado como el modelo final, superando tanto al baseline lineal como al oversampling con SMOTE.
- **Ningún threshold es universalmente "correcto"** — la elección entre un enfoque más conservador (menos falsos positivos, threshold ≈ 0.55) o uno más agresivo (mayor recall, threshold ≈ 0.35) debe estar dictada por el apetito de riesgo de la institución y el costo relativo de aprobar a un mal cliente vs. rechazar a uno bueno.
- **Los datos puramente demográficos tienen un techo real y limitado** para este tipo de predicción. En un entorno de producción, incorporar datos externos de buró de crédito y variables macroeconómicas probablemente generaría una discriminación sustancialmente mejor.
- Este proyecto resalta una lección central en el modelado aplicado de riesgo crediticio: **definir correctamente la etiqueta y entender las limitaciones de los datos es tan importante como la elección del algoritmo.**

## ⚠️ Limitaciones

- El dataset carece de un campo de fecha/timestamp, lo que requirió un enfoque basado en supuestos para el manejo de IDs duplicados.
- Se identificaron y documentaron colisiones de ID entre clientes distintos, en vez de resolverlas silenciosamente.
- El conjunto de variables está limitado a datos demográficos al momento de la solicitud — no se contó con historial externo de buró de crédito.

## 🚀 Cómo Ejecutarlo

```bash
# Clonar el repositorio
git clone https://github.com/SergioCastillo-Codes/Credit-Risk-Scoring.git
cd credit-risk-scoring

# Instalar dependencias
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn

# Descargar application_record.csv y credit_record.csv desde Kaggle 
# (ver sección de Fuente de Datos) y colocarlos en esta carpeta

# Abrir y correr el notebook
jupyter notebook credit_risk_scoring.ipynb
```

## 👤 Autor

**Sergio Luis Castillo Mata** — Credit BI Engineer Jr. en Grupo Financiero Afirme, Actuario (FCFM-UANL), próximo estudiante de Maestría en Ciencia de Datos (FCFM-UANL).

[LinkedIn](https://www.linkedin.com/in/sergio-luis-castillo-mata-a92ba21bb/) · [GitHub](https://github.com/SergioCastillo-Codes)
