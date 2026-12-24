# Proyecto Final Data Science — Análisis y Predicción del Precio de Alojamientos en Airbnb (PPDAC)

> **Flujo de ejecución consolidado en [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb):**
> Todas las etapas del proyecto se encuentran integradas en un único notebook secuencial (**179 celdas**: 91 Markdown y 88 de código ejecutadas en orden `[1]`–`[88]`):
> 1. **Sección 1 — Análisis Exploratorio de Datos** (`1.1`–`1.14`, celdas 4–118) — Exploración inicial y auditoría de variables
> 2. **Sección 2 — Limpieza inicial** (`2.1`–`2.5`, celdas 119–133) — Limpieza inicial, deduplicación y selección base de columnas
> 3. **Sección 3 — División Train / Test** (`3.1`–`3.4`, celdas 134–145) — Separación en entrenamiento y prueba (Train/Test Split)
> 4. **Sección 4 — Preprocesamiento** (`4.1`–`4.6`, celdas 146–166) — Imputación, agrupación de categorías y codificación One-Hot (ajustado solo en Train)
> 5. **Sección 5 — Modelado y Evaluación** (`5.1`–`5.4`, celdas 167–178) — Entrenamiento y evaluación del modelo baseline de regresión
>
> *Nota: los números de celda citados en este documento corresponden a la posición 1-based dentro de [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb).*

## Resumen Ejecutivo

Este proyecto aborda un problema de **regresión supervisada** orientado a estimar el precio por noche de alojamientos en Airbnb a partir de atributos físicos, tipología y ubicación. Partiendo de **261.894 registros y 55 columnas** (`54` features y `1` variable objetivo: `price`), se ejecutó un pipeline reproducible sin fuga de datos (*data leakage*):

- **Saneamiento:** eliminación de `207` duplicados operativos (por identidad del inmueble y anfitrión), estandarización de texto en categóricas y depuración de `47` columnas sin señal suficiente, con alta cardinalidad/ruido o riesgo de fuga, conservando **261.687 registros y 8 columnas** (`7` features + `price`).
- **Preprocesamiento anti-leakage:** partición `67% / 33%` (`175.330` train / `86.357` test, `random_state=42`), imputación por mediana ajustada exclusivamente en train (`bathrooms=1.0`, `bedrooms=1.0`, `beds=2.0`), agrupación de `property_type` al Top 20 + `"OTHER"` (`21` categorías) y `OneHotEncoder` sobre `property_type`, `room_type` y `city`, generando **137 features finales** en formato Parquet.
- **Modelado baseline (`LinearRegression` sobre `log1p(price)`):** en el conjunto de test alcanzó **`R² = 0.6141`**, **`MAE = 0.38` (`0.3811`)**, **`MSE = 0.25` (`0.2502`)** y **`RMSE = 0.50` (`0.5002`)** en escala logarítmica, con desempeño prácticamente idéntico en train (`R² = 0.6124`), lo que evidencia ausencia de sobreajuste en esta primera iteración.

---

# 1. Definición del Problema y Carga

## Contexto: ¿Qué problema estamos intentando resolver?

Determinar **cuál es el precio real de un alojamiento de Airbnb** a partir de las características observables de la publicación. Para un anfitrión, fijar un precio demasiado alto reduce la ocupación; fijarlo demasiado bajo implica pérdida de ingresos. Para la plataforma o un analista de mercado, contar con un estimador base transparente permite detectar publicaciones sobrevaloradas o subvaloradas y entender qué factores explican la variación tarifaria.

## Objetivo: ¿Cuál es la pregunta analítica principal?

**¿Cuáles son las características que determinan el precio por noche de un alojamiento en Airbnb y con qué precisión puede predecirse mediante un modelo de regresión baseline?**

## Ingesta y Descripción de las Fuentes

- **Fuente:** Kaggle — [Airbnb Property Rental Price](https://www.kaggle.com/datasets/datavidia/airbnb-property-rental-price)
- **Archivo local de entrada:** `data/raw/train.csv` (cargado en la sección 1, celda 6, y recargado desde cero en la sección 2, celda 120, de [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb)).
- **Descripción:** Contiene información general de alojamientos de Airbnb a nivel internacional: atributos físicos, detalles de anfitriones, ubicación geográfica, precios, disponibilidad futura, reseñas, puntuaciones y actividad estimada.

## Volumen Inicial

- **Filas (observaciones):** `261.894`
- **Columnas (variables):** `55`
  1. `54` features
  2. `1` variable objetivo / label (`price`)
- **Uso de memoria en pandas:** `109.9 MB`
- **Tipos de datos detectados en carga:** `25` `str`, `20` `float64`, `10` `int64`

## Detalle de las Columnas

### Identificación y detalles del anuncio
- `id`: Identificador único para cada anuncio.
- `name`, `description`: Título y descripción textual del listado.
- `property_type`: Tipo de propiedad (ej. `Entire rental unit`, `Entire home`, `Private room in home`).
- `room_type`: Nivel de privacidad / tipo de habitación (`Entire home/apt`, `Private room`, `Hotel room`, `Shared room`).
- `accommodates`: Número máximo de huéspedes que admite el alojamiento.
- `bathrooms`, `bathrooms_text`, `bedrooms`, `beds`: Atributos físicos de capacidad y baños.
- `amenities`: Lista (en formato string JSON) de servicios y comodidades ofrecidos por el anuncio.

### Información del anfitrión (`host`)
- `host_id`, `host_name`: Identificador único y nombre del anfitrión.
- `host_since`: Fecha en que el anfitrión se unió a Airbnb.
- `host_location`, `host_about`: Ubicación declarada y autodescripción del anfitrión.
- `host_response_time`, `host_response_rate`, `host_acceptance_rate`: Métricas de tiempo y tasa de respuesta y aceptación de reservas.
- `host_is_superhost`: Indica si el anfitrión tiene categoría "Superhost" (`t`/`f`).
- `host_neighbourhood`: Barrio donde reside el anfitrión (si se informa).
- `host_listings_count`, `host_total_listings_count`: Cantidad de anuncios del anfitrión.
- `host_verifications`, `host_has_profile_pic`, `host_identity_verified`: Estado de verificación y perfil del anfitrión.

### Datos de ubicación
- `latitude`, `longitude`: Coordenadas geográficas del anuncio.
- `neighbourhood`, `neighborhood_overview`, `neighbourhood_cleansed`: Descripción y nombre del barrio (versión estandarizada en `neighbourhood_cleansed`).
- `city`: Ciudad o región donde se encuentra el alojamiento (`108` únicas).

### Precios y disponibilidad
- `price`: **Variable objetivo.** Precio por noche del alojamiento (rango observado en el dataset: `0.00` a `1000.00`).
- `has_availability`: Indica si el anuncio tiene disponibilidad (`t`/`f`).
- `availability_30`, `availability_60`, `availability_90`, `availability_365`: Días disponibles en distintos horizontes futuros.
- `availability_eoy`: Disponibilidad hasta fin de año.

### Puntuaciones de reseñas y actividad
- `number_of_reviews`, `number_of_reviews_ltm`, `number_of_reviews_l30d`, `number_of_reviews_ly`: Cantidad total de reseñas y en últimos 12 meses (`ltm`), 30 días (`l30d`) y último año (`ly`).
- `first_review`, `last_review`: Fechas de la primera y la última reseña.
- `review_scores_rating`, `review_scores_accuracy`, `review_scores_cleanliness`, `review_scores_checkin`, `review_scores_communication`, `review_scores_location`, `review_scores_value`: Desglose de calificaciones por categoría.
- `reviews_per_month`: Promedio mensual de reseñas.
- `estimated_occupancy_l365d`, `estimated_revenue_l365d`: Estimaciones de ocupación e ingresos de los últimos 365 días.

---

# 2. Limpieza y Análisis Exploratorio (EDA)

Esta etapa combina el diagnóstico (**sección 1 — Análisis Exploratorio de Datos**) y las acciones efectivamente aplicadas (**sección 2 — Limpieza inicial**) en [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb).

## 2.1 Saneamiento de Datos

### Tratamiento de nulos

1. **Variable objetivo (`price`):** presenta **`0` valores nulos** (`0.00%`).
2. **Columnas con nulos en el dataset crudo (`37` de `55`):** en la sección 1.3 (celda 14) de `pipeline_completo.ipynb` se decidió **no imputar antes de descartar columnas ni antes del split**, evitando trabajo innecesario y fuga de datos.

| Bloque | Columnas destacadas | Nulos | % sobre 261.894 | Decisión final |
|---|---|---:|---:|---|
| Host | `host_neighbourhood` | 158.979 | 60,70% | Columna descartada |
| Disponibilidad / Actividad | `availability_eoy`, `number_of_reviews_ly`, `estimated_occupancy_l365d`, `estimated_revenue_l365d` | 139.665 | 53,33% | Columnas descartadas |
| Ubicación / Texto | `neighborhood_overview` | 134.207 | 51,24% | Columna descartada |
| Ubicación | `neighbourhood` | 134.206 | 51,24% | Columna descartada |
| Host | `host_about` | 126.186 | 48,18% | Columna descartada |
| Host | `host_location` | 66.830 | 25,52% | Columna descartada |
| Reseñas | `review_scores_*` (7 cols) | 50.952 – 50.967 | 19,46% | Columnas descartadas |
| Reseñas | `reviews_per_month`, `first_review`, `last_review` | 50.951 | 19,45% | Columnas descartadas |
| Host | `host_response_time`, `host_response_rate` | 40.247 | 15,37% | Columnas descartadas |
| Host | `host_acceptance_rate` | 22.546 | 8,61% | Columna descartada |
| Ubicación | `neighbourhood_cleansed` | 8.693 | 3,32% | Columna descartada |
| Host | `host_is_superhost` | 7.373 | 2,82% | Columna descartada |
| Anuncio | `description` | 6.093 | 2,33% | Columna descartada |
| Disponibilidad | `has_availability` | 2.286 | 0,87% | Columna descartada |
| **Físicas (retenidas)** | **`beds`** | **490** | **0,19%** | **Imputada post-split (mediana Train)** |
| **Físicas (retenidas)** | **`bedrooms`** | **352** | **0,13%** | **Imputada post-split (mediana Train)** |
| Físicas | `bathrooms_text` | 234 | 0,09% | Columna descartada |
| **Físicas (retenidas)** | **`bathrooms`** | **125** | **0,05%** | **Imputada post-split (mediana Train)** |
| Host | `host_since`, `host_identity_verified`, `host_has_profile_pic`, `host_verifications`, `host_total_listings_count`, `host_listings_count` | 123 | 0,05% | Columnas descartadas |
| Host | `host_name` | 114 | 0,04% | Columna descartada |

> **Observación sobre `bathrooms` vs. `bathrooms_text`:** en los `125` registros donde `bathrooms` es nulo, `bathrooms_text` también es nulo (`100%`). Además, `bathrooms_text` agrega otros `109` nulos adicionales (total `234`), por lo que no permite recuperar datos faltantes y aporta ruido de cardinalidad (`66` categorías válidas).

En `data/processed/raw_clean.csv` (tras deduplicar y descartar columnas), solo persisten nulos mínimos en `bathrooms` (`125`), `bedrooms` (`346`) y `beds` (`490`), que se imputan posteriormente en la sección 4.1 (celda 153) de `pipeline_completo.ipynb`.

### Duplicados

- **Duplicados exactos de fila completa:** `0`.
- **Duplicados por `id`:** `0`.
- **Duplicados funcionales (mismo inmueble y anfitrión):** se evaluó el subconjunto de 10 columnas identificatorias: `name`, `description`, `property_type`, `host_id`, `host_name`, `latitude`, `longitude`, `host_location`, `host_about` y `amenities`. Se detectaron **`207` registros duplicados** (`keep="first"`), cuyas diferencias radicaban únicamente en campos variables de reseñas y scoring.
- **Acción en la sección 2.1 (celda 123) de `pipeline_completo.ipynb`:** se eliminaron los `207` duplicados, pasando de **`261.894` a `261.687` filas**.

### Errores de tipo, formato y consistencia

- **Tipos de datos:** en las `8` columnas retenidas (`property_type`, `room_type`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `price`, `city`) los tipos nativos (`str`, `int64`, `float64`) son correctos.
- **Estandarización de strings (sección 2.4, celda 130):** se aplicó `clean_string()` a `property_type`, `room_type` y `city` para colapsar espacios múltiples, recortar extremos (`.strip()`), normalizar apóstrofos tipográficos (`[‘’`´]` → `'`) y convertir a minúsculas (`0` registros con mayúsculas remanentes en `raw_clean.csv`).
- **Auditoría de valores absurdos (`bathrooms == 0`):** en la sección 1.10 (celdas 81–86) de `pipeline_completo.ipynb` se clasificaron los alojamientos con `0` baños en:
  - `suspect_entire_zero_bug`: **`821`** propiedades enteras residenciales (ej. `Entire rental unit`: `522`, `Entire home`: `119`, `Entire condo`: `78`) con texto explícito `"0 baths"`. Al compararlas contra pares con `bathrooms >= 1` dentro de la misma `(ciudad, accommodates)` (`86` celdas, `560` sospechosos cubiertos), presentaron mediana logarítmica **ligeramente superior** (`weighted_diff_med_log = +0.0460`, ratio mediano `1.0817`), lo que indica que el `"0"` es un probable error de carga y no una propiedad real sin baño.
  - `shared_or_room_zero`: `740` (habitaciones privadas/compartidas donde es plausible).
  - `niche_zero_expected`: `55` (carpas, barcos, cabañas de nicho, etc.).
  - `review_other_zero`: `34`.
  - **Estado real en pipeline:** aunque en el EDA se anotó la intención de remover esos `821` casos, en la sección 2 de `pipeline_completo.ipynb` **no se ejecutó el filtrado de filas** (`261.687` filas finales y `1.643` registros con `bathrooms == 0` aún presentes en `raw_clean.csv`). Se documenta como pendiente en la sección de Limitaciones.
- **Rango de `price`:** `min = 0.00` (`1` registro exacto con precio `0`), `max = 1000.00` (`1.183` registros, `0,45%` del dataset, exactamente en el tope `1000.00`).

---

## 2.2 Visualizaciones Significativas y Hallazgos

En la sección 1 de [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb) se generaron **13 gráficos** (exportados a [`entregable/imagenes/`](imagenes/) y numerados como **Figuras 1 a 13**). A continuación se integran todos en su análisis correspondiente —superando ampliamente el mínimo de 3 exigido por la consigna—, junto con su referencia exacta al notebook, el **porqué** de elegir cada visualización y qué implica para el modelado:

### 1. Histograma y KDE de `price` (sección 1.5, celda 21)

![Figura 1 — Histograma y KDE de la distribución de price](imagenes/01_price_histograma_kde.png)

* **Figura 1 — Referencia:** [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb), sección `1.5`, celda `21` (`imagenes/01_price_histograma_kde.png`).
* **¿Por qué este gráfico?:** Antes de elegir métricas, transformaciones o modelos de regresión, es indispensable inspeccionar la **forma completa** de la variable objetivo (`price`). Combinar un histograma (`bins=30`) con una curva de densidad KDE permite detectar en un solo vistazo si la distribución es normal, multimodal, sesgada o si presenta truncamientos artificiales (como el pequeño repunte visible en el extremo `1000`).
* **Qué muestra:** fuerte concentración de anuncios en precios bajos-medios (entre `~50` y `200`) y una cola larga hacia la derecha que se extiende hasta `1000`.
* **Evidencia numérica:**
  - Media: **`207.08`** *(corrige el valor `207.03` del borrador inicial)*
  - Mediana: **`136.00`**
  - Diferencia media − mediana: **`71.08`**
  - Desvío estándar: **`197.30`**
  - Percentiles clave: `p1 = 29.0`, `Q1 (p25) = 81.0`, `p50 = 136.0`, `Q3 (p75) = 250.0`, `p90 = 473.0`, `p95 = 680.35`, `p99 = 950.0`, `max = 1000.0`.
* **Interpretación y decisión:** el precio presenta **asimetría positiva (sesgo a la derecha)** y no sigue una distribución normal. Por ello, en el modelado se transforma la variable objetivo con `np.log1p(price)` para estabilizar la varianza y evitar que los valores extremos dominen el error cuadrático.

### 2. Boxplot de `price` y detección de outliers por IQR (sección 1.5, celdas 25–27)

![Figura 2 — Diagrama de caja y bigotes (boxplot) de price](imagenes/02_price_boxplot_outliers.png)

* **Figura 2 — Referencia:** [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb), sección `1.5`, celda `25` (`imagenes/02_price_boxplot_outliers.png`).
* **¿Por qué este gráfico?:** El histograma muestra el perfil global, pero no resume de forma directa los **cuartiles, la dispersión robusta (IQR) ni el umbral formal de valores atípicos**. El boxplot —mostrando simultáneamente la mediana (línea roja oscura) y la media (rombo rojo)— cuantifica visualmente cuánto arrastran los valores altos al promedio y si los *outliers* son puntos aislados o una franja continua y densa.
* **Qué muestra:** caja compacta entre `81.0` (`Q1`) y `250.0` (`Q3`), con la media (`207.08`, rombo rojo) muy por encima de la mediana (`136.00`, línea roja) y una densa nube continua de valores atípicos (naranja) por encima del bigote superior.
* **Cálculo IQR:** `IQR = 250.0 - 81.0 = 169.0`; límite superior `Q3 + 1.5 × IQR = 503.5` → **`22.740` outliers (`8,68%` de los registros)**.
* **Interpretación y decisión:** no se trata de unos pocos errores aislados, sino de un submercado real de alto precio (y posibles diferencias de moneda, como se detalla en el punto 3). Eliminarlos amputaría casi el 9% del negocio; por eso se documentó una matriz comparativa de estrategias (`log1p`, pérdida robusta Huber/L1, GLM Gamma/Tweedie, cuantiles y modelos en 2 etapas) y se optó por **`log1p(price)`** en esta primera iteración.

### 3. Distribución geográfica por `city` y Top 10 por precio promedio (sección 1.6, celdas 31–38)

En esta subsección se generaron **4 gráficos complementarios** para evaluar tanto el **balance de volumen** entre las `108` ciudades como la **relación entre ciudad y precio** (y así detectar si las ciudades más caras tienen suficiente soporte muestral):

![Figura 3 — Histograma y KDE de cantidad de publicaciones por ciudad](imagenes/03_city_histograma_frecuencias.png)

* **Figura 3 — Referencia:** [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb), sección `1.6`, celda `31` (`imagenes/03_city_histograma_frecuencias.png`).
* **¿Por qué este gráfico?:** Con `108` categorías distintas, un gráfico de barras tradicional sería ilegible. El histograma de frecuencias por ciudad permite diagnosticar rápidamente si los mercados están equilibrados o si existe una **cola larga** de ciudades pequeñas con riesgo de sobreajuste al codificarlas.
* **Qué muestra:** fuerte asimetría de volumen: cerca de `70` ciudades concentran menos de `~2.000` publicaciones (la más chica es `Pacific Grove` con `70` registros), mientras unas pocas metrópolis/regiones superan los `10.000–16.890` anuncios.

![Figura 4 — Gráfico de torta de publicaciones por ciudad (Top 10 vs. resto)](imagenes/04_city_torta_top10_vs_resto.png)

* **Figura 4 — Referencia:** [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb), sección `1.6`, celda `32` (`imagenes/04_city_torta_top10_vs_resto.png`).
* *Nota visual: el título interno de la imagen dice "Top 5 vs. resto" por reutilización de texto en el notebook, pero el código grafica efectivamente el **Top 10**.*
* **¿Por qué este gráfico?:** Complementa al histograma traduciendo el desbalance a **proporción sobre el total del dataset**, lo que facilita comunicar qué porcentaje del negocio se concentra en los mercados líderes frente al resto.
* **Qué muestra:** las **10 ciudades con más publicaciones** (`London` `6,4%` / `16.890`, `Paris` `6,1%` / `16.008`, `Sicily` `5,2%` / `13.686`, `Puglia` `4,1%` / `10.792`, `Los Angeles` `3,6%` / `9.421`, `Hawaii` `3,1%` / `8.006`, `South Aegean` `2,8%` / `7.379`, `Rio de Janeiro` `2,6%` / `6.864`, `Crete` `2,3%` / `6.126`, `New York City` `2,3%` / `5.988`) concentran **`38,63%`** (`101.160` filas), mientras que las otras `98` ciudades se reparten el **`61,37%`** restante (`160.734` filas).

![Figura 5 — Top 10 ciudades por precio promedio](imagenes/05_city_top10_precio_promedio.png)

* **Figura 5 — Referencia:** [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb), sección `1.6`, celda `36` (`imagenes/05_city_top10_precio_promedio.png`).
* **¿Por qué este gráfico?:** El gráfico de barras ordenadas es la forma más clara de comparar el **nivel promedio del target (`price`)** entre categorías y comprobar si `city` discrimina precios —además de servir como *sanity check* de dominio sobre la escala monetaria.
* **Qué muestra:** las 10 ciudades con mayor precio promedio son `Oslo` (`787.92`, med `818.5`), `Copenhagen` (`780.14`, med `810.0`), `Prague` (`764.62`, med `799.0`), `Bangkok` (`754.94`, med `793.0`), `Cape Town` (`715.28`, med `743.0`), `Taipei` (`710.38`, med `730.0`), `Istanbul` (`681.80`, med `700.0`), `Mexico City` (`626.90`, med `610.0`), `Rio de Janeiro` (`529.63`, med `504.0`) y `Mornington Peninsula` (`426.41`, med `371.0`).

![Figura 6 — Distribución interna y participación global de las 10 ciudades más caras](imagenes/06_city_participacion_top10_caras.png)

* **Figura 6 — Referencia:** [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb), sección `1.6`, celda `38` (`imagenes/06_city_participacion_top10_caras.png`).
* **¿Por qué este gráfico?:** Un promedio alto puede ser engañoso si proviene de pocos registros. Esta doble torta se diseñó específicamente para **cruzar precio con soporte muestral**: el panel izquierdo desglosa qué peso tiene cada una de las 10 ciudades más caras entre sí, y el derecho revela cuánto representan sobre el volumen total del dataset.
* **Qué muestra:** solo **`Rio de Janeiro`** coincide en ambos tops (concentrando **`42,1%`** de las `16.300` filas de este grupo, seguida por `Mexico City` `16,9%`, `Copenhagen` `8,2%`, `Bangkok` `7,4%`, `Cape Town` `6,9%`, `Mornington Peninsula` `6,3%`, `Istanbul` `5,1%`, `Oslo` `4,1%`, `Prague` `2,0%` y `Taipei` `0,9%`). En conjunto, las 10 ciudades más caras representan únicamente el **`6,2%`** del total de publicaciones (`93,8%` corresponde al resto), descartando que simplemente dominen el dataset y abriendo la hipótesis de escalas monetarias distintas.

* **Hallazgo crítico de calidad de datos (hipótesis a verificar):** al contrastar esas medianas (`504–818.5`, con `p90` cercano a `900–1000`) frente a mercados tradicionalmente caros como `London` (med `131.0`), `Paris` (med `148.0`), `New York City` (med `138.0`) o `Los Angeles` (med `148.0`), surge una **fuerte hipótesis de mezcla de monedas locales sin convertir a USD** (y truncamiento del dataset en `price = 1000.0`). Por esta razón, `city` absorbe enormes diferencias de escala en el modelo lineal (ver sección 4) y debe auditarse la unidad monetaria antes de llevar el modelo a producción.

### 4. Matriz de correlación Spearman: variables del anfitrión vs. `price` (sección 1.7, celda 42)

![Figura 7 — Matriz de correlación de Spearman entre variables del anfitrión y price](imagenes/07_host_correlacion_spearman.png)

* **Figura 7 — Referencia:** [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb), sección `1.7`, celda `42` (`imagenes/07_host_correlacion_spearman.png`).
* **¿Por qué este gráfico?:** Se eligió un **mapa de calor (heatmap) de correlación de Spearman** en lugar de Pearson porque tanto `price` como las métricas del anfitrión presentan asimetrías, outliers y variables ordinales/binarias; Spearman captura relaciones **monótonas no lineales** con menor sensibilidad a extremos. Además, la matriz completa permite detectar **colinealidad** entre predictoras antes de modelar.
* **Qué muestra:** correlaciones de rango entre `price` y `9` atributos del host (`host_tenure_days`, `host_response_rate`, `host_acceptance_rate`, `host_is_superhost`, `host_listings_count`, `host_total_listings_count`, `host_has_profile_pic`, `host_identity_verified`, `host_response_time_num`).
* **Hallazgos clave:**
  - Todas las correlaciones con `price` son prácticamente nulas: **`|ρ| ≤ 0.06`** (máximas: `host_total_listings_count = 0.06`, `host_listings_count = 0.05`, `host_tenure_days = 0.05`, `host_is_superhost = 0.04`).
  - En cambio, existe fuerte colinealidad interna entre `host_listings_count` y `host_total_listings_count` (`ρ = 0.95`), y correlación moderada entre `host_acceptance_rate` y `host_response_time_num` (`0.45`).
* **Interpretación y decisión:** el perfil administrativo del anfitrión no determina el precio base del alojamiento; se descarta el bloque completo (`15` columnas).

### 5. Distribución y ablación de `property_type` (sección 1.8, celdas 45–54)

Para auditar la cardinalidad (`141` categorías únicas) de `property_type` antes de decidir si incluirla o agruparla, se generaron **2 gráficos**:

![Figura 8 — Histograma de frecuencias por tipo de propiedad (property_type)](imagenes/08_property_type_histograma_frecuencias.png)

* **Figura 8 — Referencia:** [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb), sección `1.8`, celda `45` (`imagenes/08_property_type_histograma_frecuencias.png`).
* *Nota visual: el título interno dice "por ciudad" por reutilización de código, pero el gráfico corresponde a `property_type`.*
* **¿Por qué este gráfico?:** Con `141` tipos de propiedad distintos, este histograma de frecuencias (`bins=50`) evidencia de inmediato la presencia de una **cola larga extrema** de categorías raras que dispararían la dimensionalidad y el ruido en una codificación One-Hot sin agrupación previa.
* **Qué muestra:** más de `120` tipos de propiedad aparecen poquísimas veces (`69` categorías tienen `n < 30` y `50` tienen `n < 10`), mientras un puñado concentra decenas de miles de registros (un único valor supera las `106.000` filas).

![Figura 9 — Gráfico de torta Top 5 vs. resto en property_type](imagenes/09_property_type_torta_top5_vs_resto.png)

* **Figura 9 — Referencia:** [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb), sección `1.8`, celda `47` (`imagenes/09_property_type_torta_top5_vs_resto.png`).
* *Nota visual: el título interno dice "por ciudad" por reutilización de código, pero corresponde a `property_type` (Top 5 vs. resto).*
* **¿Por qué este gráfico?:** Permite cuantificar qué **cuota del mercado** absorben apenas las 5 categorías dominantes frente a las `136` restantes, justificando visualmente una estrategia de agrupación *Top K + `"OTHER"`*.
* **Qué muestra:** el **Top 5 cubre el `77,7%`** de todos los registros (`Entire rental unit` `40,6%` / `106.394` filas, `Entire home` `15,2%`, `Entire condo` `8,3%`, `Private room in rental unit` `7,3%`, `Private room in home` `6,2%`), dejando solo `22,3%` para las `136` categorías restantes.
* **Cobertura acumulada adicional:** Top 10 **`86,48%`** (`226.491` filas), Top 15 **`92,26%`** (`241.613` filas) y Top 20 **`95,19%`** (`249.300` filas).
* **Validación cuantitativa (ablación 5-fold CV con `Ridge(alpha=1.0)` sobre `accommodates + city`):**

| Configuración | `mae_log` | `rmse_log` | `mae_global` (USD) | `mae_p99` (USD) | `mae_nichos` (USD) |
|---|---:|---:|---:|---:|---:|
| Sin `property_type` | `0.4202` | `0.5476` | `84.31` | `464.28` | `96.16` |
| Con `property_type` (Top 15 + `OTHER` por fold) | **`0.3939`** | **`0.5163`** | **`79.96`** | **`434.63`** | **`94.77`** |

* **Interpretación y decisión:** `property_type` reduce el error en **todos los frentes** (incluso en nichos y en el percentil 99). Se retiene, pero agrupando la cola larga fuera del Top 20 en `"OTHER"` (en la sección 4.2.1, celda 158, de `pipeline_completo.ipynb`, aprendido solo en train) para evitar memorizar categorías fantasma.

### 6. Distribución y redundancia de `bathrooms_text` (sección 1.10, celdas 72–74)

Como auditoría previa a descartar `bathrooms_text` en favor de la variable numérica `bathrooms`, se generaron **2 gráficos** en la sección `1.10` del notebook:

![Figura 10 — Histograma de frecuencias por categoría de bathrooms_text](imagenes/10_bathrooms_text_histograma_frecuencias.png)

* **Figura 10 — Referencia:** [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb), sección `1.10`, celda `72` (`imagenes/10_bathrooms_text_histograma_frecuencias.png`).
* *Nota visual: el título interno dice "por ciudad" por reutilización de código, pero corresponde a `bathrooms_text`.*
* **¿Por qué este gráfico?:** Antes de decidir si conviene parsear texto o conservar una columna categórica, el histograma de frecuencias (`bins=10`) revela su **cardinalidad efectiva** (`66` categorías válidas + `234` nulos) y si existen decenas de etiquetas marginales que añaden ruido frente a un único número limpio (`bathrooms`).
* **Qué muestra:** más de `60` categorías tienen conteos muy bajos, mientras una sola etiqueta concentra cerca de `138.000` registros.

![Figura 11 — Gráfico de torta Top 5 vs. resto en bathrooms_text](imagenes/11_bathrooms_text_torta_top5_vs_resto.png)

* **Figura 11 — Referencia:** [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb), sección `1.10`, celda `74` (`imagenes/11_bathrooms_text_torta_top5_vs_resto.png`).
* *Nota visual: el título interno dice "por ciudad" por reutilización de código, pero corresponde a `bathrooms_text` (Top 5 vs. resto).*
* **¿Por qué este gráfico?:** Confirma visualmente la concentración en pocas descripciones estándar (`1 bath`, `2 baths`, etc.) y dimensiona qué parte quedaría fragmentada en categorías menores (`61` etiquetas en el `"Resto"`).
* **Qué muestra:** el Top 5 agrupa el **`87,9%`** de los registros con valor (`1 bath`: `52,6%`, `2 baths`: `15,9%`, `1 private bath`: `8,2%`, `1 shared bath`: `6,1%`, `1.5 baths`: `5,0%`), mientras `Resto` reúne `12,1%`. Como además tiene **más nulos que `bathrooms`** (`234` vs. `125`) y no logra recuperar ninguno de los `125` nulos de `bathrooms`, resulta redundante y **se descarta**.

### 7. Matrices de correlación Spearman: disponibilidad (sección 1.12, celda 102) y reseñas/actividad (sección 1.13, celda 105)

#### 7.1 Bloque de disponibilidad vs. `price`

![Figura 12 — Matriz de correlación de Spearman entre variables de disponibilidad y price](imagenes/12_disponibilidad_correlacion_spearman.png)

* **Figura 12 — Referencia:** [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb), sección `1.12`, celda `102` (`imagenes/12_disponibilidad_correlacion_spearman.png`).
* *Nota visual: el título interno dice "características del host" por reutilización de código, pero corresponde a variables de **disponibilidad** vs. `price`.*
* **¿Por qué este gráfico?:** Evalúa en una sola matriz dos criterios de descarte clave para variables numéricas futuras: (1) si existe señal monótona relevante con `price` (primera fila/columna) y (2) cuánta **redundancia / multicolinealidad** hay entre distintos horizontes temporales (`30`, `60`, `90`, `365`, `eoy`).
* **Qué muestra:** correlaciones prácticamente nulas con `price` (`availability_30/60/90 = -0.03`, `availability_365 = 0.00`, `availability_eoy = 0.04`) y altísima colinealidad interna (`30–60 = 0.95`, `60–90 = 0.98`, `30–90 = 0.90`, `365–eoy = 0.98`). Se descartan las `6` columnas de disponibilidad.

#### 7.2 Bloque de reseñas y actividad vs. `price`

![Figura 13 — Matriz de correlación de Spearman entre reseñas, actividad y price](imagenes/13_resenas_actividad_correlacion_spearman.png)

* **Figura 13 — Referencia:** [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb), sección `1.13`, celda `105` (`imagenes/13_resenas_actividad_correlacion_spearman.png`).
* *Nota visual: el título interno dice "características del host" por reutilización de código, pero corresponde a **reseñas y actividad** vs. `price`.*
* **¿Por qué este gráfico?:** Al agrupar `13` métricas de reseñas, reputación y actividad estimada frente a `price`, este heatmap de Spearman permite detectar rápidamente qué subgrupo aporta señal, dónde existe redundancia entre sub-puntajes y confirmar anomalías sospechosas de *leakage* (como `estimated_revenue_l365d` siendo la más alta sin ser una característica intrínseca del inmueble).
* **Qué muestra:** correlaciones débiles con `price` (`review_scores_location = 0.20`, `estimated_revenue_l365d = 0.19`, `review_scores_rating = 0.12`, `estimated_occupancy_l365d = -0.11`, resto `|ρ| ≤ 0.10`), fuerte colinealidad interna (ej. `number_of_reviews_ltm` vs. `number_of_reviews_ly = 0.97`; `estimated_occupancy_l365d` vs. `number_of_reviews_ltm = 0.93`; `review_scores_rating` vs. `accuracy = 0.78`, `value = 0.74`, `cleanliness = 0.71`), entre `19,46%` y `53,33%` de nulos, y **`estimated_revenue_l365d` conlleva riesgo de *target leakage*** por construirse directamente a partir del precio. Se descartan las `16` columnas del bloque.

### 8. Análisis complementarios de variables clave y descartadas (sin gráfico, sección 1 de `pipeline_completo.ipynb`)
- **`room_type` (sección 1.9, celdas 57–67):** solo `4` categorías sin nulos ni colas chicas (`Entire home/apt`: `78,04%`, mediana `151.0`; `Private room`: `21,00%`, mediana `79.0`; `Hotel room`: `0,57%`, mediana `215.0`; `Shared room`: `0,39%`, mediana `42.0`). Una vivienda entera tiene una mediana **`1,91×`** mayor que una habitación privada y **`3,60×`** mayor que una compartida; dentro de cada ciudad (`108` comparadas), la brecha mediana `log_price(Entire) - log_price(Private)` es `0.665` (IQR `0.477–0.852`). **Se retiene.**
- **Variables numéricas físicas retenidas (correlación Spearman con `price`):** `accommodates` (**`ρ = 0.430`**), `bedrooms` (**`ρ = 0.399`**), `beds` (**`ρ = 0.347`**) y `bathrooms` (**`ρ = 0.343`**). Son las variables numéricas con mayor señal individual sobre el precio.
- **`neighbourhood_cleansed` (sección 1.11, celdas 88–95):** fuerte señal intraciudad (`eta²` de `0.236` en Los Ángeles a `0.390` en Vaud; `0.296` en NYC), pero alta complejidad operativa: `5.548` pares `ciudad || barrio`, **`118` colisiones de nombre entre ciudades** y **`72,75%` de los pares con `n < 30`** (`12,71%` de las filas). **Postergada para v2** (con *target encoding* regularizado out-of-fold).
- **`amenities` (sección 1.14, celdas 107–118):** `0,09%` vacíos, pero **`31.771` comodidades únicas** con mediana de `33` ítems por anuncio (`p90 = 55`). La correlación Spearman entre cantidad de amenities y `log1p(price)` es baja (**`ρ = 0.158`**). Aunque ítems específicos de lujo (`private pool`: residuo mediano `+0.772`, `private hot tub`: `+0.508`) o económicos (`lock on bedroom door`: `-0.610`, `paid washer`: `-0.484`) muestran señal, procesar 31k tokens queda **postergado para v2**.

---

# 3. Preprocesamiento y Feature Engineering

Para **evitar fuga de datos (*data leakage*)**, el pipeline separa los datos **antes** de ajustar cualquier transformador (**secciones 3 y 4** de [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb)).

## 3.1 Separación Train / Test (sección 3, celdas 134–145)

- **Entrada:** `data/processed/raw_clean.csv` (`261.687` filas, `7` features + `price`).
- **Configuración ejecutada (celda 142):** `train_test_split(X, y, test_size=0.33, random_state=42)` (reproducible con semilla fija `42`).
  - **Train:** `175.330` filas (`67%`) → `x_train.csv`, `y_train.csv`
  - **Test:** `86.357` filas (`33%`) → `X_test.csv`, `y_test.csv`
  - *(Nota: el texto Markdown de la celda 136 menciona 80% / 20% solo a modo de referencia general, aclarando explícitamente que el código ejecutado utiliza `test_size=0.33`.)*

## 3.2 Transformaciones Ajustadas Exclusivamente en Train (sección 4, celdas 146–166)

1. **Imputación de nulos (`SimpleImputer(strategy="median")`):**
   - Ajustado con `fit_transform` en `X_train` y aplicado con `transform` en `X_test`.
   - Medianas aprendidas en train: **`bathrooms = 1.0`**, **`bedrooms = 1.0`**, **`beds = 2.0`**.

| Variable | Nulos en Train (antes) | Nulos en Test (antes) | Mediana aprendida (Train) | Nulos (después) |
|---|---:|---:|---:|---:|
| `bathrooms` | 86 | 39 | `1.0` | `0` |
| `bedrooms` | 217 | 129 | `1.0` | `0` |
| `beds` | 322 | 168 | `2.0` | `0` |

2. **Reducción de cardinalidad en `property_type`:**
   - Se seleccionaron las **20 categorías más frecuentes exclusivamente en `X_train`** (que cubren **`95,24%`** del set de entrenamiento).
   - Todas las demás categorías (incluyendo cualquiera que apareciera solo en test) se mapearon a **`"OTHER"`**, resultando en **`21` categorías** tanto en train como en test.

3. **Codificación de variables categóricas (`OneHotEncoder`):**
   - Parámetros: `handle_unknown="ignore"`, `sparse_output=False`.
   - Ajustado con `fit_transform` en `X_train_pt` y aplicado con `transform` en `X_test_pt` sobre `["property_type", "room_type", "city"]`.
   - Se concatenaron las `4` variables numéricas imputadas (`accommodates`, `bathrooms`, `bedrooms`, `beds`) con las columnas One-Hot:
     - Numéricas: **`4`**
     - `property_type_*`: **`21`**
     - `room_type_*`: **`4`**
     - `city_*`: **`108`**
     - **Total final de features: `137`**

4. **Verificación y persistencia:**
   - Aserciones validadas: `0` nulos en `X_train_final` y `X_test_final`, índices alineados con `y_train` e `y_test`.
   - Archivos Parquet guardados en `data/processed/processd_model/`:
     - `x_train.parquet`: `(175330, 137)`
     - `X_test.parquet`: `(86357, 137)`
     - `y_train.parquet`: `(175330, 1)`
     - `y_test.parquet`: `(86357, 1)`

> **Pasos documentados como no aplicados en v1 (secciones 4.3, 4.4 y 4.5, celdas 161–163 de `pipeline_completo.ipynb`):** el *escalado de variables* no se aplicó en el baseline (para `LinearRegression` sin penalización no altera predicciones ni `R²`, aunque será necesario al incorporar modelos regularizados o basados en distancias/gradientes); el *tratamiento de valores atípicos* se gestionó vía transformación `np.log1p(price)` en lugar de recortar filas; y la *selección automatizada de características* quedó planteada para iteraciones futuras al incorporar nuevas *features*.

## 3.3 Justificación de Selección y Descarte de Variables

| Grupo de variables | Cant. | Estado | Justificación basada en datos |
|---|---:|---|---|
| **Físicas numéricas** (`accommodates`, `bathrooms`, `bedrooms`, `beds`) | 4 | **Mantenidas** | Mayor correlación Spearman con `price` (`0.343–0.430`), bajo porcentaje de nulos (`≤ 0,19%`) y sentido económico directo. |
| **Tipología** (`property_type`, `room_type`) | 2 | **Mantenidas** | `room_type` captura brechas de `1,91×` a `3,60×`; `property_type` (Top 20 + `OTHER`) mejoró `mae_log`, `rmse_log`, `mae_global` y `mae_p99` en ablación CV. |
| **Ciudad** (`city`) | 1 | **Mantenida** | Ancla macroeconómica de mercado (`108` ciudades, sin nulos). |
| **Identificación / texto libre** (`id`, `name`, `description`) | 3 | Descartadas | Metadatos sin estructura tabular o texto libre de alto costo/ruido para un baseline. |
| **Baños en texto** (`bathrooms_text`) | 1 | Descartada | Redundante frente a `bathrooms`, mayor cantidad de nulos (`234` vs. `125`) y alta cardinalidad (`66`). |
| **Comodidades** (`amenities`) | 1 | Descartada (v1) | `31.771` etiquetas únicas, checklist genérico de ruido y correlación baja en conteo (`ρ = 0.158`). Candidata a ingeniería selectiva en v2. |
| **Anfitrión** (`host_*`) | 15 | Descartadas | Correlación Spearman casi nula con `price` (`|ρ| ≤ 0.06`), altos nulos (`host_neighbourhood` `60,7%`, `host_about` `48,2%`) y colinealidad (`0.95`). |
| **Ubicación detallada** (`neighbourhood`, `neighborhood_overview`, `neighbourhood_cleansed`, `latitude`, `longitude`) | 5 | Descartadas (v1) | Texto libre/nulos altos (`51,2%`), micro-nichos (`72,75%` de pares con `n < 30`) o coordenadas crudas que requieren features espaciales o modelos de árboles. |
| **Disponibilidad** (`has_availability`, `availability_*`) | 6 | Descartadas | Correlación prácticamente nula (`|ρ| ≤ 0.04`), colinealidad extrema (`0.90–0.98`) y `53,3%` de nulos en `availability_eoy`. |
| **Reseñas y actividad** (`number_of_reviews*`, `first/last_review`, `review_scores_*`, `reviews_per_month`, `estimated_*`) | 16 | Descartadas | Correlaciones débiles (`|ρ| ≤ 0.20`), altos nulos (`19,5%–53,3%`) y riesgo de *target leakage* en `estimated_revenue_l365d`. |
| **Variable objetivo** (`price`) | 1 | **Target (`y`)** | Transformada con `log1p` durante entrenamiento/evaluación. |

---

# 4. Modelado y Evaluación

Implementado en la **sección 5** (celdas 167–178) de [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb).

## 4.1 Configuración del Entrenamiento

- **Datos:** archivos Parquet generados en la sección 4.6 (celda 166) de `pipeline_completo.ipynb` (`175.330` train / `86.357` test, `137` features).
- **Transformación de la variable objetivo:**
  $$y_{\log} = \log(1 + \text{price})$$
  elegida para reducir la fuerte asimetría positiva (`media = 207.08` vs `mediana = 136.00`) y estabilizar la varianza de los errores.
- **Modelo entrenado (celda 172):** `sklearn.linear_model.LinearRegression()` (regresión lineal ordinaria, OLS).
- **Intercepto ajustado (celda 174):** `4.2898` (`4.289792`).

## 4.2 Resultados y Métricas

Evaluación en **escala `log1p(price)`** (el conjunto de test permaneció estrictamente separado durante todo el entrenamiento):

| Métrica | Test (reportado en sección 5.4, celda 177) | Test (4 decimales) | Train (diagnóstico) | Interpretación |
|---|---:|---:|---:|---|
| **MAE** | **`0.38`** | `0.3811` | `0.3810` | Error absoluto medio en escala logarítmica (~`±38%` aprox. en términos multiplicativos cercanos a 0; exacto: `e^0.3811 − 1 ≈ 46%` hacia arriba / `1 − e^-0.3811 ≈ 32%` hacia abajo). |
| **MSE** | **`0.25`** | `0.2502` | `0.2511` | Error cuadrático medio en escala `log1p`. |
| **RMSE** | **`0.50`** | `0.5002` | `0.5011` | Raíz del MSE en escala `log1p`. |
| **R²** | **`0.6141`** | `0.6141` | `0.6124` | El modelo explica el **`61,41%`** de la variabilidad de `log1p(price)` usando solo 7 variables originales. |

- **Diagnóstico de sobreajuste (Train vs. Test):** la brecha es nula (`R²` train `0.6124` vs. test `0.6141`; `MAE` train `0.3810` vs. test `0.3811`), lo que confirma buena capacidad de generalización y **ausencia de overfitting**.

## 4.3 Interpretación de Coeficientes Principales

Al mapear los `137` coeficientes del modelo entrenado en la sección 5.2 de `pipeline_completo.ipynb` a sus nombres de columna en `x_train.parquet` *(diagnóstico adicional de lectura directa sobre el mismo modelo)*:

- **Variables numéricas físicas:**
  - `bathrooms`: **`+0.0931`**
  - `bedrooms`: **`+0.0881`**
  - `accommodates`: **`+0.0868`**
  - `beds`: **`-0.0274`** *(signo negativo esperable por multicolinealidad: manteniendo constantes `accommodates` y `bedrooms`, más camas en el mismo espacio suele asociarse a alojamientos más compactos o económicos).*
- **Tipo de habitación (`room_type`):**
  - `entire home/apt`: **`+0.3608`**
  - `hotel room`: **`+0.3318`**
  - `private room`: **`+0.0840`**
  - `shared room`: **`-0.7765`**
- **Tipo de propiedad (`property_type` — extremos):**
  - Más altos: `room in boutique hotel` (`+0.5537`), `room in hotel` (`+0.4687`), `entire villa` (`+0.3199`), `entire serviced apartment` (`+0.1958`), `private room in bed and breakfast` (`+0.1761`).
  - Más bajos: `private room in home` (`-0.3753`), `private room in townhouse` (`-0.3045`), `private room in rental unit` (`-0.2905`), `private room in condo` (`-0.2150`), `entire guest suite` (`-0.1927`).
- **Ciudad (`city` — extremos):**
  - Más altos: `taipei` (`+2.1129`), `prague` (`+1.9440`), `oslo` (`+1.8736`), `istanbul` (`+1.8504`), `bangkok` (`+1.8128`).
  - Más bajos: `riga` (`-0.8988`), `athens` (`-0.7891`), `porto` (`-0.7826`), `thessaloniki` (`-0.7254`), `sicily` (`-0.6294`).
  - *(Estos coeficientes extremos refuerzan la hipótesis de monedas no normalizadas en las ciudades del tope.)*

## 4.4 Diagnóstico de Retransformación a Escala Original (USD)

*(Verificación complementaria ejecutada sobre el mismo modelo `LinearRegression`, no impresa en la sección 5 de `pipeline_completo.ipynb`.)*

| Escenario de evaluación en USD (`expm1(y_pred_log)`) | MAE (USD) | RMSE (USD) | R² |
|---|---:|---:|---:|
| Sin *clipping* ni corrección de Jensen/Duan | `79.07` | `302.67` | `-1.3507` |
| Con *clipping* simple al rango observado `[0, 1000]` | **`76.34`** | **`131.17`** | **`0.5585`** |

- **Por qué ocurre el salto de RMSE y R² sin *clipping*:** aunque las predicciones medianas y `p99` siguen muy bien la distribución real (`log_pred` mediano `4.939` vs. real `4.920`; `p99` `6.755` vs. `6.858`), una sola propiedad extrema en test (`city_istanbul`, `property_type_OTHER`, `room_type_private room`, `accommodates=16`, `bathrooms=25`, `bedrooms=25`, `beds=50`; precio real `600.0`) generó `y_pred_log = 10.803` → **`expm1(10.803) = 49.179,76`**, disparando el error cuadrático. Esto demuestra la importancia de acotar extremos o usar modelos no lineales/regularizados al retransformar predicciones exponencialmente.

## 4.5 Comparación de Modelos

En la sección 5 de `pipeline_completo.ipynb` actualmente se entrenó **un único modelo baseline (`LinearRegression`)**, por lo que no existe aún una tabla comparativa multi-algoritmo en test final. Sin embargo, como referencia experimental previa en la **sección 1.8 (celda 54)** del mismo [`pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb), se ejecutó una **validación cruzada 5-fold con `Ridge(alpha=1.0)`** para comparar la inclusión de `property_type`:
- `Ridge` (`accommodates + city`): `mae_log = 0.4202`, `rmse_log = 0.5476`.
- `Ridge` (`accommodates + city + property_type Top 15`): `mae_log = 0.3939`, `rmse_log = 0.5163`.
- `LinearRegression` en la sección 5.4 (`4` numéricas + `room_type` + `property_type Top 20` + `city`): `mae_log = 0.3811`, `rmse_log = 0.5002`, `R² = 0.6141` (mejora adicional consistente al sumar `bathrooms`, `bedrooms`, `beds`, `room_type` y ampliar a Top 20).

---

# 5. Conclusiones, Recomendaciones y Limitaciones

## 5.1 ¿Qué aprendimos de los datos?

1. **La ubicación macro, la privacidad y el tamaño mandan:** solo `7` variables originales (`city`, `room_type`, `property_type`, `accommodates`, `bedrooms`, `bathrooms`, `beds`) explican **`61,41%`** de la varianza de `log1p(price)` sin sobreajuste.
2. **Los metadatos del anfitrión y las métricas de actividad no predicen el precio base:** variables como Superhost, tasas de respuesta, antigüedad, disponibilidad futura y puntajes de reseñas muestran correlaciones de Spearman marginales (`|ρ| ≤ 0.06` en host, `≤ 0.04` en disponibilidad y `≤ 0.20` en reseñas), además de altos porcentajes de nulos y colinealidad interna.
3. **El precio tiene una distribución fuertemente asimétrica y sensible a anomalías de origen:** con media `207.08` vs. mediana `136.00`, `22.740` outliers por IQR (`> 503.5`), un tope exacto en `1000.0` (`1.183` filas) y ciudades de moneda local fuerte/débil (`Oslo`, `Copenhagen`, `Prague`, `Bangkok`, `Taipei`, `Istanbul`, `Mexico City`, `Rio de Janeiro`) encabezando los precios promedio muy por encima de Londres, París o Nueva York.
4. **Controlar la cardinalidad paga dividendos:** reducir `property_type` de `141` categorías a Top 20 + `"OTHER"` evita memorizar nichos de 1–10 filas y reduce el error global y del percentil 99.
5. **Un solo registro extremo rompe una retransformación lineal sin cota:** aunque el desempeño en escala logarítmica es sólido, el uso de `expm1` sin *clipping* ni tratamiento de outliers en features numéricas amplifica errores de extrapolación de forma exponencial.

## 5.2 ¿Qué acción debería tomar el negocio basada en el modelo?

1. **Usar el modelo actual como *price benchmark* / rango orientativo inicial (MVP) por ciudad:** permite sugerir precios base a nuevos anfitriones o detectar anuncios atípicos (por encima o por debajo de lo esperado según ciudad, capacidad y tipología), mostrando preferentemente **bandas de precio** en lugar de un valor puntual rígido, dada la dispersión residual (`MAE_log ≈ 0.38`).
2. **Auditar y homologar urgentemente las monedas del dataset fuente antes de tomar decisiones entre mercados:** hasta confirmar si `price` mezcla monedas locales y USD (y qué representa el tope `1000.0`), el modelo **no debe usarse para comparar rentabilidad entre ciudades**, ni para consolidar ingresos globales.
3. **Priorizar la calidad de carga en campos físicos críticos:** exigir validaciones en el formulario de publicación para evitar errores como unidades enteras con `0` baños (`821` casos detectados) o valores extremos incoherentes (`25` baños / `50` camas en una `private room`).
4. **Invertir el esfuerzo analítico en ubicación intraciudad y amenities diferenciadoras:** el negocio obtendrá mayor retorno incorporando barrio (`eta²` de `0.24` a `0.39` dentro de una misma ciudad) y servicios de alto impacto (piscina privada, hot tub, cocina/aire acondicionado) que recopilando más variables del perfil del anfitrión.

## 5.3 Limitaciones y Mejoras Futuras

### Limitaciones de datos y decisiones pendientes de v1
- **Posible mezcla de monedas y truncamiento en `price = 1000`:** requiere verificación contra metadatos de origen y conversión homogénea a USD (o segmentación por mercado/país).
- **Los `821` registros `"0 baths"` en unidades enteras** fueron identificados en la sección 1.10 (celdas 81–86), pero **aún no se eliminaron ni corrigieron** en la sección 2 de `pipeline_completo.ipynb` (`1.643` filas con `bathrooms == 0` persisten).
- **Un único modelo entrenado en la sección 5 de `pipeline_completo.ipynb`:** falta comparar `LinearRegression` contra modelos regularizados (`Ridge`, `Lasso`, `ElasticNet`) y no lineales basados en árboles (`RandomForest`, `HistGradientBoosting`, `LightGBM`, `XGBoost`).
- **Sin corrección de sesgo al volver a USD:** al aplicar `expm1`, la desigualdad de Jensen subestima el valor esperado real ($E[e^Z] \neq e^{E[Z]}$). Para reportes en dólares se debe aplicar *Duan's smearing* y/o modelado directo con pérdida Gamma/Tweedie o cuantílica, además de *clipping* aprendido en train.
- **Colinealidad y falta de `drop='first'` / regularización:** `OneHotEncoder` mantiene todas las dummies junto con el intercepto (dependencia lineal perfecta con columnas categóricas) y no se escalaron variables numéricas ni se aplicaron filtros de outliers en `bathrooms`, `bedrooms` o `beds`.
- **Variables prometedoras postergadas:** `neighbourhood_cleansed`, coordenadas (`latitude`, `longitude`) y subconjuntos curados de `amenities` quedaron fuera de esta primera iteración.

### Hoja de ruta recomendada para v2
1. Confirmar y normalizar la moneda de `price` (y evaluar el impacto del tope `1000.0`).
2. Depurar o imputar los `821` casos `0 baths` y acotar outliers físicos aprendidos en train (winsorización por percentil).
3. Implementar `Pipeline` / `ColumnTransformer` de scikit-learn y comparar al menos 3 familias de modelos (`Ridge`, `HistGradientBoostingRegressor`, `LightGBM` / `XGBoost`) con validación cruzada `KFold`.
4. Incorporar *feature engineering* de alto valor:
   - *Target encoding* regularizado (out-of-fold) para `city || neighbourhood_cleansed`.
   - Variables binarias de `amenities` diferenciadoras (ej. piscina, hot tub, aire acondicionado, estacionamiento, cerradura en habitación).
   - Ratios físicos (`beds_per_bedroom`, `accommodates_per_bath`, `guests_per_bedroom`) y distancia al centro o clusters geográficos a partir de `latitude`/`longitude`.
5. Reportar métricas tanto en `log1p(price)` como en USD (con corrección *smearing* y *clipping* validado), junto con análisis de residuos por ciudad y rango de precio.

---

# 6. Revisión de Criterios de Aceptación Globales (`README.md`)

| Criterio | Estado actual | Observaciones concretas sobre `pipeline_completo.ipynb` |
|---|---|---|
| **Reproducibilidad** | Cumplido | Las 5 etapas están consolidadas en [`notebooks/pipeline_completo.ipynb`](../notebooks/pipeline_completo.ipynb) con las **88 celdas de código ejecutadas secuencialmente** (`[1]`–`[88]`, `0` celdas sin `execution_count`). |
| **Documentación** | Cumplido / Pulible | Todas las secciones cuentan con celdas Markdown explicativas, la sección 3 (celda 136) ya aclara el `test_size=0.33`, las secciones `4.3`–`4.5` (celdas 161–163) documentan por qué no se aplicó escalado/clipping/selección automática y la sección 5 (celda 178) incluye conclusiones finales. Como detalle menor, algunas menciones internas aún nombran archivos previos (`clean_init.ipynb` en celdas 19, 87 y 119; `modelado.ipynb` en celda 1) y la celda 178 agrega el texto `"(se imputaron)"` sobre los `821` casos `bathrooms == 0` aunque en la sección 2 no fueron filtrados ni imputados como nulos. |
| **Rigurosidad técnica (sin *data leakage*)** | Cumplido en lo esencial | El split (sección 3) se realiza antes de imputar, agrupar `property_type` (Top 20 en train) y aplicar `OneHotEncoder` (sección 4). El descarte de `estimated_revenue_l365d` previene fuga del target. Pendiente: filtrar los `821` casos `0 baths` y auditar la mezcla de monedas. |
| **Claridad visual** | Parcial (mejorable) | Se generaron 13 gráficos claros con títulos y etiquetas, pero varios títulos en la sección 1 quedaron copiados de celdas anteriores (ej. celda 32 dice *Top 5* cuando grafica *Top 10*; celdas 45, 47, 72 y 74 dicen *por ciudad* —y *Top 5* en 47 y 74— cuando grafican `property_type` o `bathrooms_text`; celdas 102 y 105 dicen *características del host* cuando grafican disponibilidad y reseñas). Corregir esos títulos elevará la calidad del informe. |
| **Enfoque de negocio** | Cumplido | Este documento conecta los hallazgos estadísticos y las métricas del modelo con decisiones concretas de pricing, calidad de datos y hoja de ruta analítica. |
