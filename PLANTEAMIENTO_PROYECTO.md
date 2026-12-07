# Sistema Big Data en la Nube para Clasificación de Cobertura de Suelo y Detección Bitemporal de Cambios Territoriales mediante Imágenes Satelitales Sentinel-2 y Redes Neuronales Convolucionales

## 1. Información General del Proyecto

- **Institución:** Instituto Politécnico Nacional (IPN) — Unidad Profesional Interdisciplinaria en Ingeniería Campus Tlaxcala (UPIIT).
- **Programa Académico:** Ingeniería en Inteligencia Artificial — Sexto Semestre (Parcial III).
- **Asignatura:** Big Data.
- **Docente:** Dr. Esaú Eliezer Escobar Juárez.
- **Equipo:**
  - Eduardo Manuel Padilla Niño — 2024710147
  - Carlos Antonio López Prieto — 2024710132
  - Eliphelet Natanael Olvera Rodríguez — 2024710161
- **Repositorio:** `https://github.com/EdManu17/Big-Data-Proyecto-Final`
- **Ruta local de trabajo:** `C:\Users\epadi\almacen\universidad\periodo2027_1\materia\bigData\3\proyecto_big_data`

---

## 2. Planteamiento del Problema, Motivación y Objetivos

### 2.1 Descripción del problema
El monitoreo del uso y cobertura del suelo (*Land Use and Land Cover*, LULC) es un problema central para la planeación territorial, la conservación ambiental y la gestión urbana. En el estado de Tlaxcala, la franja que comprende las faldas oeste y suroeste del **Parque Nacional La Malinche** junto con su cinturón urbano-agrícola (municipios como Chiautempan, Tlaxcala, Tetlanohcan, Teolocholco y San Pablo del Monte) experimenta presiones territoriales simultáneas:

1. **Pérdida y degradación de cobertura forestal** en las laderas del volcán a causa de incendios forestales, tala y afectaciones fitosanitarias como el escarabajo descortezador.
2. **Expansión de la mancha urbana e industrial** sobre zonas tradicionalmente dedicadas a agricultura anual, pastizales y vegetación herbácea.

Inspeccionar manualmente miles de hectáreas mediante fotointerpretación satelital es un proceso lento, costoso y difícil de replicar de manera sistemática. Por otra parte, los archivos satelitales multitemporales y los conjuntos de entrenamiento de teledetección implican decenas de miles de imágenes, metadatos espaciales y métricas radiométricas que superan un flujo artesanal en hojas de cálculo o scripts aislados. Se requiere una canalización (*pipeline*) de Big Data reproducible, escalable y desacoplada que integre almacenamiento de archivos crudos en la nube, analítica tabular/geoespacial, clasificación profunda por visión artificial y visualización ejecutiva e interactiva.

### 2.2 Objetivo general
Diseñar, implementar y documentar un pipeline integral de Big Data en la nube que automatice la ingesta, procesamiento, almacenamiento columnar, análisis exploratorio, clasificación mediante Redes Neuronales Convolucionales (CNN), detección bitemporal de cambios de cobertura de suelo (2018 vs. 2025) y visualización BI y geoespacial unificada en Python sobre la región La Malinche – cinturón urbano-agrícola de Tlaxcala.

### 2.3 Objetivos específicos
1. **Ingesta y Data Lake en la nube (costo $0):** Automatizar la descarga y validación de integridad del conjunto de datos etiquetado **EuroSAT RGB** (27,000 imágenes Sentinel-2) y de dos escenas satelitales reales de **Sentinel-2 L2A** correspondientes a temporada seca de **2018** ($T_1$) y **2025** ($T_2$) sobre Tlaxcala, organizándolos en un **Data Lake compartido en Google Drive** (montado directamente en Google Colab).
2. **Procesamiento por lotes y formato columnar:** Extraer metadatos radiométricos, verificar calidad de imagen (corrupción, dimensiones, duplicados por hash MD5), teselar los mosaicos reales en una cuadrícula georreferenciada uniforme ($64 \times 64$ píxeles) y persistir los datos estructurados en formato **Apache Parquet** con compresión Snappy.
3. **Almacenamiento analítico y EDA:** Cargar los archivos Parquet directamente en **Google BigQuery Sandbox** utilizando tablas clusterizadas y soporte geoespacial (`GEOGRAPHY`), ejecutando consultas SQL para el Análisis Exploratorio de Datos (EDA).
4. **Modelado predictivo comparativo y explicabilidad:** Entrenar y comparar bajo un mismo protocolo experimental dos arquitecturas CNN mediante *Transfer Learning* en **PyTorch** sobre GPU en **Google Colab** (**ResNet50** vs. **EfficientNet-B0**), evaluar su significancia estadística mediante la **prueba de McNemar** y generar mapas de explicabilidad visual con **Grad-CAM**.
5. **Inferencia bitemporal y analítica de cambios (con mitigación de *Domain Shift*):** Aplicar el modelo CNN ganador sobre los mismos cuadrantes exactos en 2018 y 2025, almacenar las predicciones en BigQuery y calcular mediante vistas SQL tanto la **matriz de transición detallada (10 clases)** como una **matriz robusta en 4 macro-categorías ecológicas** en hectáreas, junto con alertas de cambio de alta confianza.
6. **Visualización BI y Geoespacial Unificada en Python:** Conectar en vivo a BigQuery Sandbox una capa 100% reproducible por código en Python compuesta por **3 tableros ejecutivos BI en alta resolución (300 DPI)** generados automáticamente desde las vistas SQL y una aplicación web ligera e interactiva de **4 pestañas en Streamlit** que consuma consultas en vivo de BigQuery y activos visuales/Grad-CAM precalculados para comparar el "antes y después" (2018 vs. 2025), explorar el mapa de cambios y auditar el EDA del dataset.

---

## 3. Justificación Técnica de la Arquitectura y Tecnologías

### 3.1 Justificación de Google BigQuery (Sandbox) + Data Lake en Google Drive frente a un clúster local Hadoop/Hive/Spark
Aunque los ecosistemas clásicos como Hadoop (HDFS + MapReduce/Hive) o clústeres locales de Spark resuelven el procesamiento distribuido, su operación manual en equipos locales introduce sobrecarga de infraestructura (configuración SSH, replicación manual, límites de RAM/disco local y falta de acceso concurrente remoto).

Este proyecto adopta una **arquitectura moderna de Big Data *serverless* en la nube a costo cero y sin requisitos de facturación** basada en **Google Drive (Data Lake de objetos binarios)** y **Google BigQuery Sandbox (Data Warehouse analítico)**, la cual cumple los mismos principios distribuidos con ventajas técnicas directas:
- **Desacoplamiento cómputo-almacenamiento:** BigQuery opera sobre el sistema de archivos distribuido *Colossus* y el motor de ejecución masivamente paralelo *Dremel* (almacenamiento columnar *Capacitor*), permitiendo ejecutar consultas SQL agregadas y espaciales sobre decenas de miles de registros sin aprovisionar ni administrar servidores.
- **Separación de datos binarios y metadatos:** Las imágenes satelitales crudas, escenas GeoTIFF, parches y pesos `.pth` residen en el Data Lake compartido en Google Drive, mientras que sus atributos tabulares, coordenadas `GEOGRAPHY` y predicciones se ingieren en formato Apache Parquet directamente a BigQuery (`load_table_from_file`), evitando cuellos de botella de lectura binaria durante las consultas analíticas.
- **Reproducibilidad sin barreras de facturación:** Al utilizar **BigQuery Sandbox** (10 GB de almacenamiento y 1 TB de consultas al mes sin tarjeta de crédito) junto con cargas por lotes idempotentes (`WRITE_TRUNCATE`) y vistas SQL, cualquier persona puede reproducir el pipeline completo a costo $0 y con acceso concurrente en la nube mediante permisos IAM.

### 3.2 Justificación de Microsoft Planetary Computer (Sentinel-2 STAC API) frente a Google Maps API
Se descartó el uso de la API de Google Maps debido a que: (a) únicamente expone la captura satelital más reciente sin control histórico por fecha específica ($T_1$ vs. $T_2$), (b) aplica compresión visual con pérdida orientada a cartografía de consumo y (c) sus términos de servicio restringen la extracción masiva de mosaicos para inferencia de Machine Learning.

En su lugar se emplea la **API STAC de Microsoft Planetary Computer (colección `sentinel-2-l2a`)**:
- **Sinergia exacta de sensor y escala:** El dataset **EuroSAT** proviene directamente del satélite **Sentinel-2** a una resolución espacial de $10\text{ m/píxel}$. Consultar escenas de Sentinel-2 L2A garantiza que el modelo evalúe imágenes capturadas por el mismo sensor óptico, a la misma resolución y con las mismas bandas RGB (`B04` Rojo, `B03` Verde, `B02` Azul).
- **Acceso abierto y reproducible:** No requiere llaves privadas ni registro institucional, permitiendo que cualquier persona ejecute los scripts del repositorio y obtenga exactamente las mismas escenas de 2018 y 2025.

### 3.3 Justificación de PyTorch en Google Colab (GPU) y comparativa de dos CNNs
BigQuery es un motor analítico de datos estructurados y no está diseñado para entrenar redes convolucionales sobre tensores de imágenes en GPU. Separar el cómputo de entrenamiento en **Google Colab con GPU (PyTorch + `timm`)** permite aprovechar aceleración CUDA, precisión mixta (AMP), *Data Augmentation* espacial y visualización de mapas de activación (**Grad-CAM**).

La comparación entre **ResNet50** (~25.6 millones de parámetros, arquitectura residual clásica) y **EfficientNet-B0** (~5.3 millones de parámetros, arquitectura moderna de escalado compuesto) aporta rigor experimental: permite evaluar con métricas cuantitativas y la prueba estadística de **McNemar** el equilibrio real entre exactitud (`F1-macro`), costo computacional (tiempo de entrenamiento y latencia de inferencia por lote) y tamaño del modelo antes de elegir el modelo en producción.

### 3.4 Justificación de la visualización BI y geoespacial unificada en Python (Streamlit + Tableros Ejecutivos BI)
- **Tableros Ejecutivos BI en Python (`05_app_streamlit/generar_tableros_bi_bq.py`, conectados en vivo a BigQuery Sandbox):** Reemplazan herramientas externas manuales (como Looker Studio) por una capa de **Business Intelligence (BI) 100% reproducible por código** (`matplotlib`/`seaborn` a 300 DPI) que consulta en vivo `v_eda_clases`, `model_evaluation_metrics`, `v_matriz_confusion` y `v_deteccion_cambios` (siempre con `create_bqstorage_client=False`), generando paneles ejecutivos con tarjetas KPI, gráficas de gobernanza, comparativa CNN y monitoreo espacial sin archivos intermedios manuales.
- **Aplicación Web Interactiva en Streamlit (`05_app_streamlit/app.py`, 4 pestañas):** Unifica la analítica BI interactiva (`Plotly`) con la **interacción geoespacial y explicabilidad visual de Deep Learning**: comparador deslizable (*before/after*) de imágenes satelitales 2018 vs. 2025, mapa interactivo por celda de cuadrícula (`Folium`), inspector de parches con mapas de calor Grad-CAM y pestaña en vivo de EDA/gobernanza (`v_eda_clases`) con exportación a CSV. Para garantizar estabilidad y velocidad en despliegue web gratuito (límite de 1 GB de RAM en Streamlit Community Cloud), los mapas Grad-CAM y mosaicos RGB se **precalculan en Colab** y se sirven como activos PNG ligeros (< 15 MB).

---

## 4. Arquitectura del Sistema

El pipeline sigue una **Arquitectura Medallón (Bronze → Silver → Gold)** totalmente modular, reproducible y libre de costos de facturación:

```text
+======================================================================================+
|                           CAPA 1: INGESTA Y DATA LAKE (BRONZE)                       |
|  [Fuente A: EuroSAT RGB (27,000 imgs)]   [Fuente B: Planetary Computer Sentinel-2]   |
|  (Descarga automatizada .zip en Python)  (STAC API: Tlaxcala T1=2018 & T2=2025)      |
|                           \                     /                                    |
|                            v                   v                                     |
|           Data Lake Compartido (Google Drive) -> /BigData_Tlaxcala/raw/              |
+======================================================================================+
                                       |
                                       v
+======================================================================================+
|                    CAPA 2: PROCESAMIENTO Y FORMATO COLUMNAR (SILVER)                 |
|  Python (Pillow, Rasterio, NumPy, PyArrow):                                          |
|  1. Validación de integridad (corruptos, canales, dimensiones, hash MD5 duplicados)  |
|  2. Calibración radiométrica Sentinel-2 uint16 -> RGB uint8 alineada con EuroSAT     |
|  3. Reproyección a UTM 14N (EPSG:32614) y teselado exacto 64x64 px (40.96 ha/celda)  |
|  4. Extracción de metadatos estadísticos (medias/desv. RGB, brillo, % válidos)       |
|  5. Exportación a Parquet (Snappy) -> /BigData_Tlaxcala/silver/                      |
+======================================================================================+
                                       |  (Carga directa por lotes:
                                       v   load_table_from_file, WRITE_TRUNCATE)
+======================================================================================+
|            CAPA 3: DATA WAREHOUSE, EDA Y ANALÍTICA SQL (BIGQUERY SANDBOX)            |
|  Tablas: eurosat_metadata | tlaxcala_tiles (con tipo GEOGRAPHY)                      |
|  Consultas SQL: Balance de clases, auditoría de calidad, distribuciones RGB,         |
|  validación de cobertura geográfica y conteo de celdas válidas por año.              |
+======================================================================================+
                      |                                       ^
                      | (Split estratificado 70/15/15;        | (Resultados y predicciones
                      |  descompresión local /content/ SSD)   |  en Parquet -> BigQuery)
                      v                                       |
+======================================================================================+
|           CAPA 4: DEEP LEARNING E INFERENCIA BITEMPORAL (COLAB GPU - PYTORCH)        |
|  1. Entrenamiento Transfer Learning: ResNet50 vs. EfficientNet-B0 (timm + AMP)       |
|  2. Evaluación en Test (4,050 imgs): Accuracy, F1-macro, Matriz Confusión, McNemar   |
|  3. Inferencia Bitemporal: Clasificación de cada tile_id en T1 (2018) y T2 (2025)    |
|  4. Precalculo visual: Mosaicos RGB y mapas Grad-CAM PNG -> assets ligeros (<15 MB)  |
+======================================================================================+
                                       |
                                       v
+======================================================================================+
|           CAPA 5: CAPA GOLD Y VISUALIZACIÓN BI Y GEOESPACIAL EN PYTHON               |
|  BigQuery Gold: model_evaluation_metrics | eurosat_test_predictions |                |
|                 bitemporal_predictions | 5 Vistas SQL (EDA + 10 clases + 4 macros)   |
|                     /                                       \                        |
|                    v                                         v                       |
|      [Tableros Ejecutivos BI (Python)]         [App Web Streamlit (4 Pestañas)]      |
|      - Consultas en vivo a BigQuery            - Deslizador visual 2018 vs. 2025     |
|      - Panel 1: EDA y gobernanza               - Mapa interactivo de cambios (Folium)|
|      - Panel 2: CNNs y confusión               - Inspector Grad-CAM + Top-3          |
|      - Panel 3: Monitoreo Tlaxcala (300 DPI)   - Analítica Plotly, EDA y CSV en vivo |
+======================================================================================+
```

---

## 5. Fuentes de Datos, Volumen y Área de Estudio

### 5.1 Dataset de entrenamiento y evaluación: EuroSAT RGB
- **Origen:** Helber et al. (2019), derivado de imágenes del satélite Sentinel-2 (Agencia Espacial Europea).
- **Volumen total:** **27,000 imágenes** en formato `.jpg` (RGB, 3 canales, $64 \times 64$ píxeles cada una).
- **Resolución espacial:** $10\text{ m/píxel}$ (cada imagen cubre $640\text{ m} \times 640\text{ m} = 40.96\text{ hectáreas}$).
- **Peso aproximado:** ~90 MB comprimido en `.zip` (~130 MB descomprimido; **331,776,000 valores de píxel** en total).
- **Clases (10 categorías de cobertura terrestre):**

| ID | Clase (EuroSAT) | Interpretación en español | Imágenes |
| :---: | :--- | :--- | :---: |
| 0 | `AnnualCrop` | Cultivo anual | 3,000 |
| 1 | `Forest` | Bosque | 3,000 |
| 2 | `HerbaceousVegetation` | Vegetación herbácea / matorral | 3,000 |
| 3 | `Highway` | Autopista / carretera principal | 2,500 |
| 4 | `Industrial` | Zona industrial / comercial | 2,500 |
| 5 | `Pasture` | Pastizal | 2,000 |
| 6 | `PermanentCrop` | Cultivo permanente | 2,500 |
| 7 | `Residential` | Zona residencial / urbana | 3,000 |
| 8 | `River` | Río / cauce | 2,500 |
| 9 | `SeaLake` | Cuerpo de agua / lago / presa | 3,000 |

### 5.2 Datos satelitales reales para monitoreo bitemporal (Sentinel-2 L2A)
- **Fuente:** Microsoft Planetary Computer — API STAC (`https://planetarycomputer.microsoft.com/api/stac/v1`), colección `sentinel-2-l2a`.
- **Área de Interés (AOI):** Laderas oeste y suroeste del **Parque Nacional La Malinche** y su **cinturón urbano-agrícola en Tlaxcala** (abarcando zona forestal del volcán, zonas agrícolas de pie de monte y áreas urbanas de Chiautempan, Tlaxcala, Tetlanohcan, Teolocholco y San Pablo del Monte).
- **Polígono geográfico (`Bounding Box` en WGS84 / `EPSG:4326`):**
  - `min_lon = -98.2200` (Oeste)
  - `max_lon = -97.9800` (Este)
  - `min_lat = 19.1200` (Sur)
  - `max_lat = 19.3300` (Norte)
  - **Extensión aproximada:** $\approx 25.2\text{ km} \times 23.3\text{ km} \approx 587\text{ km}^2$ ($\approx 58,700\text{ hectáreas}$).
- **Cortes temporales ($T_1$ vs. $T_2$):**
  - **$T_1$ (Año base — 2018):** Temporada seca (`2018-02-01` a `2018-04-30`), filtro de nubosidad `eo:cloud_cover < 5%`.
  - **$T_2$ (Año actual — 2025):** Temporada seca (`2025-02-01` a `2025-04-30`), filtro de nubosidad `eo:cloud_cover < 5%`.
  - *Criterio fenológico:* Elegir la misma ventana de temporada seca en ambos años minimiza la presencia de nubes sobre La Malinche y evita falsos cambios debidos a variaciones estacionales por lluvias.
- **Bandas descargadas:** `B04` (Rojo, 10 m), `B03` (Verde, 10 m), `B02` (Azul, 10 m) y `SCL` (*Scene Classification Layer*, 20 m remuestreada a 10 m para filtrar píxeles con nubes, sombras de nube o sin datos).
- **Especificación de teselado (*Tiling*) y calibración radiométrica:**
  1. Reproyectar ambos mosaicos exactamente a la misma malla métrica en **UTM Zona 14N (`EPSG:32614`)** con tamaño de píxel exacto de $10\text{ m} \times 10\text{ m}$.
  2. Convertir los valores de reflectancia Sentinel-2 L2A (`uint16`, escala $0\text{–}10000$) a RGB natural de 8 bits (`uint8`, $0\text{–}255$) aplicando el mismo recorte de reflectancia en ambas fechas (ej. `np.clip(band / 3000.0, 0.0, 1.0) * 255`, validando si la versión de baseline de procesamiento Sentinel-2 en 2025 incluye el desplazamiento oficial `+1000` de `PB 04.00+` y corrigiéndolo automáticamente antes de normalizar para garantizar consistencia radiométrica estricta entre 2018 y 2025).
  3. Recortar ambos mosaicos en una **cuadrícula exacta no traslapada de $64 \times 64$ píxeles**. Cada celda (`tile_id = "r{row:03d}_c{col:03d}"`) representa exactamente **$640\text{ m} \times 640\text{ m} = 0.4096\text{ km}^2 = 40.96\text{ hectáreas}$**, garantizando sumas territoriales exactas sin doble conteo.
  4. Descartar celdas incompletas en el borde o con más de 5% de píxeles inválidos/nubes según la máscara `SCL` en cualquiera de las dos fechas, asegurando emparejamiento estricto 1 a 1 entre $T_1$ y $T_2$ (~1,350 a 1,400 pares válidos por fecha, ~2,700–2,800 parches bitemporales en total).

### 5.3 Dimensión del volumen Big Data y escalabilidad arquitectónica
Aunque las tablas consolidadas de metadatos en BigQuery concentran alrededor de **30,000 filas** (27,000 registros de EuroSAT + ~2,800 registros bitemporales de Tlaxcala), el volumen real procesado en el pipeline es propio de un escenario de **datos no estructurados a gran escala**:
- **Volumen bruto de entrada:** Cada escena completa (*granule*) de Sentinel-2 L2A cubre $100 \times 100\text{ km}$ ($10,980 \times 10,980$ píxeles por banda de 10 m en formato GeoTIFF `uint16`), lo que equivale a **~1.2 a 1.6 GB** de datos ráster crudos consultados mediante lectura parcial optimizada en la nube (COG/STAC) para las 4 bandas en ambas fechas, antes de recortarse al polígono de Tlaxcala (~150–300 MB en disco).
- **Densidad numérica:** Sumando EuroSAT RGB (**331.7 millones de valores de píxel**) y las bandas recortadas de Tlaxcala (**>34 millones de píxeles RGB + máscara SCL**), el pipeline ingiere, valida y transforma más de **365 millones de valores de píxel**.
- **Huella optimizada en almacenamiento:** Todo el Data Lake (crudos recortados, EuroSAT comprimido, Parquets, pesos de modelos y activos visuales) ocupa menos de **1 GB** en Google Drive, y los archivos columnares Parquet comprimidos con Snappy pesan apenas unos pocos megabytes.
- **Escalabilidad horizontal demostrada:** El diseño desacoplado (STAC/COG $\rightarrow$ Parquet columnar $\rightarrow$ tablas clusterizadas con tipo `GEOGRAPHY` en BigQuery) permite ampliar el polígono desde Tlaxcala ($587\text{ km}^2$) hasta todo México o múltiples años adicionales sin modificar una sola línea de la arquitectura SQL ni del esquema analítico.

---

## 6. Diseño de Almacenamiento y Esquema en Google BigQuery

- **Proyecto GCP:** Configurable vía variable de entorno `GCP_PROJECT_ID` operando en modo **Google BigQuery Sandbox** (sin tarjeta de crédito; cuenta de servicio con roles `BigQuery Data Editor` y `BigQuery Job User`).
- **Regla de compatibilidad Sandbox:** Todas las escrituras desde Python hacia BigQuery se realizan mediante trabajos de carga por lotes (`load_table_from_file` desde Parquet con `WRITE_TRUNCATE`) y definiciones declarativas de vistas (`CREATE OR REPLACE VIEW`), evitando sentencias DML (`INSERT`/`UPDATE`/`DELETE`) restringidas en Sandbox.
- **Data Lake compartido (Google Drive):** Carpeta raíz `/BigData_Tlaxcala/` con estructura Medallón:
  - `raw/eurosat_rgb/EuroSAT_RGB.zip` (almacenado comprimido para copia rápida al SSD local de Colab)
  - `raw/sentinel2_tlaxcala/2018/` y `raw/sentinel2_tlaxcala/2025/`
  - `silver/parquet/`
  - `silver/tiles_tlaxcala/2018/` y `silver/tiles_tlaxcala/2025/`
  - `gold/models/` y `gold/gradcam/`
- **Dataset en BigQuery:** `landcover_tlaxcala` (ubicación `US`).

### 6.1 Tablas principales

#### Tabla 1: `landcover_tlaxcala.eurosat_metadata` (Clusterizada por `label`)
| Columna | Tipo BigQuery | Descripción |
| :--- | :--- | :--- |
| `image_id` | `STRING` | Identificador único de imagen (ej. `Forest_0001`). |
| `label` | `STRING` | Etiqueta real de cobertura de suelo (10 clases). |
| `label_id` | `INT64` | Índice numérico de la clase (`0`–`9`). |
| `split` | `STRING` | Partición asignada (`train`, `val`, `test`) estratificada con `seed=42`. |
| `storage_path` | `STRING` | Ruta relativa dentro del Data Lake (`raw/eurosat_rgb/...`). |
| `width` | `INT64` | Ancho en píxeles (validado = 64). |
| `height` | `INT64` | Alto en píxeles (validado = 64). |
| `channels` | `INT64` | Número de canales (validado = 3). |
| `file_size_bytes` | `INT64` | Peso del archivo en bytes. |
| `md5_hash` | `STRING` | Firma hash para detección de duplicados. |
| `mean_r`, `mean_g`, `mean_b` | `FLOAT64` | Intensidad promedio por canal RGB ($0$–$255$). |
| `std_r`, `std_g`, `std_b` | `FLOAT64` | Desviación estándar por canal RGB. |
| `brightness_mean` | `FLOAT64` | Luminancia media de la imagen. |
| `is_valid` | `BOOL` | Indicador de integridad tras validación. |

#### Tabla 2: `landcover_tlaxcala.tlaxcala_tiles` (Clusterizada por `capture_year`, `tile_id`)
| Columna | Tipo BigQuery | Descripción |
| :--- | :--- | :--- |
| `tile_uid` | `STRING` | Llave única (`{capture_year}_{tile_id}`). |
| `tile_id` | `STRING` | Identificador espacial de celda (`r012_c025`), idéntico en 2018 y 2025. |
| `row_idx`, `col_idx` | `INT64` | Posición en la cuadrícula de teselado. |
| `capture_year` | `INT64` | Año de captura (`2018` o `2025`). |
| `capture_date` | `DATE` | Fecha exacta de la escena Sentinel-2 seleccionada. |
| `centroid_lat`, `centroid_lon` | `FLOAT64` | Coordenadas WGS84 del centro de la celda. |
| `geom` | `GEOGRAPHY` | Punto geográfico (`ST_GEOGPOINT(centroid_lon, centroid_lat)`). |
| `area_hectares` | `FLOAT64` | Área cubierta por la celda (`40.96`). |
| `valid_pixel_pct` | `FLOAT64` | Porcentaje de píxeles libres de nubes/nodata según banda `SCL`. |
| `mean_r`, `mean_g`, `mean_b` | `FLOAT64` | Estadísticas radiométricas del parche. |
| `storage_path` | `STRING` | Ruta relativa del parche recortado en el Data Lake. |

#### Tabla 3: `landcover_tlaxcala.model_evaluation_metrics`
Almacena los resultados comparativos de **ResNet50** vs. **EfficientNet-B0** en el conjunto de prueba (`test`, 4,050 imágenes):
- Columnas: `model_name`, `class_name` (o `'GLOBAL'`), `accuracy`, `precision_score`, `recall_score`, `f1_score`, `support`, `num_params`, `model_size_mb`, `train_time_sec`, `inference_ms_per_img`, `mcnemar_chi2`, `mcnemar_p_value`, `is_winner`.

#### Tabla 4: `landcover_tlaxcala.eurosat_test_predictions`
Almacena la predicción de ambos modelos para cada una de las 4,050 imágenes de prueba:
- Columnas: `image_id`, `model_name`, `true_label`, `pred_label`, `confidence`, `is_correct`, `top2_label`, `top2_conf`, `top3_label`, `top3_conf`.

#### Tabla 5: `landcover_tlaxcala.bitemporal_predictions`
Almacena la inferencia del modelo CNN ganador sobre cada celda de Tlaxcala para 2018 y 2025:
- Columnas: `tile_id`, `capture_year`, `model_name`, `pred_label`, `confidence`, `top2_label`, `top2_conf`, `top3_label`, `top3_conf`, `gradcam_asset_path`.

### 6.2 Vistas SQL Analíticas obligatorias en BigQuery (Capa Gold)
Todos los archivos SQL se versionarán en `02_procesamiento_bq/sql/`:
1. **`v_eda_clases`**: Conteo de imágenes por clase, distribución por `split`, promedios/desviaciones RGB y detección de duplicados por `md5_hash`.
2. **`v_matriz_confusion`**: Conteo agrupado por `(model_name, true_label, pred_label)` y porcentaje normalizado por fila para ambos modelos.
3. **`v_deteccion_cambios`**: `INNER JOIN` entre las predicciones de `2018` ($T_1$) y `2025` ($T_2$) por `tile_id` junto con `tlaxcala_tiles` (`centroid_lat`, `centroid_lon`, `geom`, `area_hectares`), calculando:
   - **Nivel fino (10 clases EuroSAT):** `clase_2018`, `conf_2018`, `clase_2025`, `conf_2025`, `cambio_detectado` (`clase_2018 != clase_2025`), `confianza_conjunta` (`LEAST(conf_2018, conf_2025)`).
   - **Nivel robusto (4 macro-categorías ecológicas para mitigar *Domain Shift*):** `macro_clase_2018`, `macro_clase_2025` y `cambio_macro` (`macro_clase_2018 != macro_clase_2025`), mediante mapeo SQL `CASE`:
     - **`Bosque`:** `Forest`
     - **`Urbano_Infraestructura`:** `Residential`, `Industrial`, `Highway`
     - **`Agricola_Vegetacion_Abierta`:** `AnnualCrop`, `PermanentCrop`, `Pasture`, `HerbaceousVegetation`
     - **`Cuerpos_Agua`:** `River`, `SeaLake`
   - **`categoria_cambio`**: clasificación semántica basada en las macro-categorías (`Perdida_Forestal` cuando `macro_clase_2018 = 'Bosque'` y `macro_clase_2025 != 'Bosque'`; `Expansion_Urbana_Industrial` cuando `macro_clase_2018 != 'Urbano_Infraestructura'` y `macro_clase_2025 = 'Urbano_Infraestructura'`; `Recuperacion_Forestal` cuando el destino es `Bosque`; `Sin_Cambio_Macro`; `Otra_Transicion`).
4. **`v_matriz_transicion_hectareas`**: Agregación por `(clase_2018, clase_2025, macro_clase_2018, macro_clase_2025)` calculando `num_celdas` y `hectareas_totales = COUNT(*) * 40.96`, permitiendo analizar tanto la matriz fina ($10 \times 10$) como la matriz ecológica consolidada ($4 \times 4$).
5. **`v_alertas_alta_confianza`**: Filtra cambios estructurales donde `cambio_macro = TRUE` y `confianza_conjunta >= 0.80`, ordenados por criticidad ambiental y confianza para alimentar el tablero, los mapas de alertas y la selección prioritaria de mapas Grad-CAM.

---

## 7. Protocolo de Modelado Predictivo y Explicabilidad (Google Colab GPU)

### 7.1 Partición, eficiencia de I/O y prevención de fuga de datos (*Data Leakage*)
- Para maximizar la velocidad de lectura en Colab, el notebook monta Google Drive, copia el archivo único `EuroSAT_RGB.zip` (~90 MB) al disco SSD local efímero de la instancia (`/content/data/`) y lo descomprime ahí antes de inicializar los `DataLoader` de PyTorch.
- Se genera una partición estratificada única sobre los 27,000 registros de EuroSAT (`seed = 42`):
  - **Entrenamiento (`train`):** 70% (18,900 imágenes).
  - **Validación (`val`):** 15% (4,050 imágenes).
  - **Prueba (`test`):** 15% (4,050 imágenes).
- Las transformaciones de *Data Augmentation* se aplican **exclusivamente** sobre `train`. El conjunto `test` permanece completamente aislado hasta la evaluación final comparativa.

### 7.2 Preprocesamiento y Data Augmentation
- **Resolución de entrada:** Redimensionado bilineal de $64 \times 64 \rightarrow 224 \times 224$ para aprovechar al máximo las representaciones jerárquicas preentrenadas en ImageNet.
- **Normalización:** Media `[0.485, 0.456, 0.406]` y desviación estándar `[0.229, 0.224, 0.225]`.
- **Aumentación en entrenamiento (invariancia satelital):**
  - `RandomHorizontalFlip(p=0.5)` y `RandomVerticalFlip(p=0.5)`.
  - Rotación discreta aleatoria en múltiplos de $90^\circ$ ($0^\circ, 90^\circ, 180^\circ, 270^\circ$).
  - `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02)` para aumentar la robustez ante variaciones leves de iluminación atmosférica entre EuroSAT y Sentinel-2 en Tlaxcala.

### 7.3 Arquitecturas comparadas y entrenamiento
Utilizando **PyTorch** y la librería **`timm`**:
1. **Modelo 1 — `resnet50` (`pretrained=True`, `num_classes=10`):** Red convolucional residual profunda (~25.6M parámetros).
2. **Modelo 2 — `efficientnet_b0` (`pretrained=True`, `num_classes=10`):** Red convolucional eficiente con bloques *MBConv* y atención *Squeeze-and-Excitation* (~5.3M parámetros).

**Hiperparámetros comunes:**
- **Función de pérdida:** `CrossEntropyLoss(label_smoothing=0.1)`.
- **Optimizador:** `AdamW` con `lr = 3e-4` y `weight_decay = 1e-4`.
- **Scheduler:** `CosineAnnealingLR`.
- **Épocas máximas:** 20 épocas con **Early Stopping** (`patience = 5`) monitoreando `val_f1_macro`.
- **Batch size:** 64 con precisión mixta automática (`torch.cuda.amp.autocast`).
- **Guardado:** Se persisten los mejores pesos (`best_resnet50.pth`, `best_efficientnet_b0.pth`) y el historial de curvas de pérdida y F1 por época (`history_*.csv`) en `/BigData_Tlaxcala/gold/models/`.

### 7.4 Criterios de evaluación y selección del modelo ganador
Ambos modelos se evalúan sobre el conjunto `test` (4,050 imágenes) calculando:
- Exactitud global (*Accuracy*), *Precision-macro*, *Recall-macro* y **F1-macro** (métrica principal).
- Reporte de clasificación detallado por clase y matriz de confusión $10 \times 10$ normalizada.
- Costo computacional: tiempo total de entrenamiento (s), latencia promedio de inferencia (ms/imagen en lote) y tamaño en disco (MB).
- **Prueba estadística de McNemar ($\alpha = 0.05$):** Contraste pareado sobre las predicciones de ambos modelos en las mismas 4,050 imágenes de prueba para verificar si existe diferencia estadísticamente significativa en el desempeño.
- **Criterio de selección:** Se selecciona como modelo ganador aquel con mayor **F1-macro** estadísticamente respaldado; en caso de empate estadístico ($p \ge 0.05$), se prioriza el modelo con mejor eficiencia computacional (menor latencia y menor peso en disco).

### 7.5 Explicabilidad visual con Grad-CAM
Se utiliza `pytorch-grad-cam` sobre la última capa convolucional del modelo ganador (`layer4[-1]` para ResNet50 o `conv_head` para EfficientNet-B0) para generar y guardar como PNGs ligeros mapas de activación superpuestos en:
1. Ejemplos correctamente clasificados de clases clave (`Forest`, `AnnualCrop`, `Residential`, `Industrial`, `Highway`).
2. Casos de confusión frecuentes detectados en la matriz de confusión.
3. Celdas representativas de Tlaxcala donde se detectaron cambios estructurales entre 2018 y 2025, verificando visualmente qué estructuras (bosque, techumbres urbanas, parcelas, vialidades) impulsaron la decisión del modelo.

### 7.6 Consideración metodológica sobre *Domain Shift* (Europa $\rightarrow$ Tlaxcala)
Dado que EuroSAT fue etiquetado con escenas europeas y se aplica en inferencia sobre el altiplano central mexicano (Tlaxcala) en temporada seca, existe un desplazamiento de dominio natural (*domain shift*): mientras clases de alto contraste estructural como `Forest` y `Residential`/`Industrial` se separan con alta confiabilidad, las parcelas cosechadas (`AnnualCrop`) pueden confundirse con `Pasture` o `HerbaceousVegetation`. Por ello, el proyecto reporta ambos niveles de granularidad (10 clases originales y 4 macro-categorías ecológicas consolidadas en BigQuery) y discute explícitamente este fenómeno con rigor científico en el análisis de resultados y conclusiones del informe técnico.

---

## 8. Inferencia Bitemporal y Detección de Cambios (2018 vs. 2025)

1. Cargar el modelo CNN ganador (`eval()` mode, sin gradientes) en GPU en Colab.
2. Ejecutar inferencia en lote sobre todos los parches válidos de `tlaxcala_tiles` para `2018` y `2025`, registrando la distribución de probabilidades Softmax (*Top-1*, *Top-2*, *Top-3*).
3. Guardar los resultados en formato Parquet y cargarlos directamente a `landcover_tlaxcala.bitemporal_predictions` en BigQuery Sandbox.
4. Ejecutar las vistas SQL de BigQuery (`v_deteccion_cambios`, `v_matriz_transicion_hectareas`, `v_alertas_alta_confianza`) para cuantificar:
   - Distribución total de cobertura de suelo en Tlaxcala en 2018 vs. 2025 (en número de celdas y hectáreas), tanto a nivel de 10 clases como en las 4 macro-categorías ecológicas.
   - Balance neto por categoría ($\Delta \text{ hectáreas} = \text{ha}_{2025} - \text{ha}_{2018}$).
   - Matriz de transición completa ($10 \times 10$ y $4 \times 4$) en hectáreas.
   - Mapa georreferenciado de cambios estructurales de alta confianza ($\ge 80\%$).
5. **Precalculo de activos visuales para Streamlit y LaTeX:** Desde Colab, exportar el mosaico RGB completo de 2018 y 2025 en resolución web optimizada y generar los pares precalculados (parche 2018 + Grad-CAM 2018 vs. parche 2025 + Grad-CAM 2025) para las principales celdas con cambio detectado (Top 50–80 celdas de mayor confianza y casos representativos por macro-categoría), guardándolos como PNGs ligeros en `05_app_streamlit/assets/` (<15 MB totales).

---

## 9. Capa de Visualización BI y Geoespacial Unificada en Python

### 9.1 Paneles Ejecutivos BI en Alta Resolución (`05_app_streamlit/generar_tableros_bi_bq.py`)
Se construye un generador reproducible en Python (`matplotlib`/`seaborn`, 300 DPI) conectado en vivo a Google BigQuery Sandbox (`create_bqstorage_client=False`, sin archivos CSV manuales ni dependencia de herramientas externas) que produce 3 tableros ejecutivos multipanel guardados en `reporte/figuras/` y `docs/`:
- **Panel BI 1 — EDA y Gobernanza del Dataset (`bi_panel1_eda_gobernanza.png`, fuente `v_eda_clases`):** Tarjetas KPI (`27,000` imágenes, `10` clases, `0` duplicados MD5, `100%` integridad), barras apiladas de partición estratificada (`train/val/test`) por clase y perfil espectral medio RGB con referencia radiométrica de Tlaxcala L2A para anticipar el *domain shift*.
- **Panel BI 2 — Evaluación y Comparativa de Modelos CNN (`bi_panel2_evaluacion_cnn.png`, fuentes `model_evaluation_metrics` y `v_matriz_confusion`):** Tarjetas KPI comparando `EfficientNet-B0` vs. `ResNet50` (Accuracy, parámetros, tamaño en disco, prueba de McNemar), gráfica de barras agrupadas de `f1_score` por clase y mapa de calor de la matriz de confusión normalizada (`pct_fila`) del modelo ganador.
- **Panel BI 3 — Monitoreo Territorial La Malinche – Tlaxcala (`bi_panel3_monitoreo_tlaxcala.png`, fuente `v_deteccion_cambios`):** Tarjetas KPI (`1,401` celdas, `57,384.96 ha`, `327` cambios macro, confianza conjunta media `0.441`), distribución espacial georreferenciada por categoría de cambio, matriz de transición $4 \times 4$ en hectáreas e histograma de confianza conjunta con umbral `0.80` evidenciando el hallazgo de *domain shift*.

### 9.2 Aplicación Web Interactiva en Streamlit (`05_app_streamlit/app.py`)
Aplicación ligera y rápida conectada en vivo a BigQuery Sandbox y a los activos visuales precalculados en `05_app_streamlit/assets/` (garantizando consumo mínimo de RAM y despliegue estable en Streamlit Community Cloud), organizada en **4 pestañas**:
1. **Comparador Antes y Después (2018 vs. 2025):**
   - Visualizador deslizable (*image comparison slider*) del mosaico completo RGB de la región La Malinche – Tlaxcala en 2018 frente a 2025.
   - Mapa interactivo con `Folium` alimentado desde BigQuery mostrando las celdas coloreadas por cobertura en 2018, en 2025 o resaltando únicamente las celdas con cambio macro-ecológico detectado, con *pop-up* interactivo por celda (`tile_id`, clase/macro-clase 2018, clase/macro-clase 2025, confianza y categoría de cambio).
2. **Inspector de Predicciones y Explicabilidad (Grad-CAM):**
   - Selector de celdas de Tlaxcala (filtrables por categoría de cambio y confianza) que despliega instantáneamente los activos precalculados lado a lado: parche 2018 + mapa Grad-CAM 2018 vs. parche 2025 + mapa Grad-CAM 2025, junto con sus barras de probabilidad *Top-3* obtenidas desde BigQuery.
3. **Analítica Territorial y Desempeño de Modelos (BigQuery):**
   - Consulta en vivo a `v_deteccion_cambios`, `v_matriz_transicion_hectareas`, `v_alertas_alta_confianza`, `model_evaluation_metrics` y `v_matriz_confusion` con selector de granularidad (10 clases vs. 4 macro-categorías), balance neto en hectáreas, comparativa ResNet50 vs. EfficientNet-B0 (McNemar) y exportación de tabla de alertas a CSV.
4. **EDA y Gobernanza del Dataset (BigQuery):**
   - Consulta en vivo a `v_eda_clases` con tarjetas KPI de integridad (`27,000` imágenes, `10` clases, `0` duplicados MD5, `100%` válidas), barras apiladas de partición `train/val/test`, perfil radiométrico medio RGB por clase y tabla resumen exportable a CSV.

---

## 10. Estructura del Repositorio, Seguridad y Plan de Ejecución

### 10.1 Estructura limpia del repositorio GitHub (`EdManu17/Big-Data-Proyecto-Final`)
```text
Big-Data-Proyecto-Final/
├── PLANTEAMIENTO_PROYECTO.md          # Este documento maestro de especificación
├── README.md                          # Guía rápida de instalación y reproducción completa
├── .gitignore                         # Reglas estrictas de exclusión de secretos y binarios pesados
├── .env.example                       # Plantilla de variables de entorno (sin secretos reales)
├── requirements.txt                   # Dependencias Python del pipeline y app
├── config.yaml                        # Parámetros globales (AOI, fechas, semillas, tablas BQ)
│
├── 01_ingesta_datalake/
│   ├── 01_descargar_eurosat.py        # Descarga y verificación de EuroSAT_RGB.zip
│   ├── 02_descargar_sentinel2_aoi.py  # Consulta STAC Planetary Computer (2018 y 2025)
│   └── 03_organizar_bronze.py         # Verificación de integridad y sincronización en Data Lake
│
├── 02_procesamiento_bq/
│   ├── 01_procesar_eurosat_parquet.py # Validación, MD5, stats RGB, split 70/15/15 -> Parquet
│   ├── 02_teselar_tlaxcala_parquet.py # Reproyección UTM 14N, calibración RGB, grid 64x64 -> Parquet
│   ├── 03_cargar_tablas_bigquery.py   # Creación de tablas Silver y carga Parquet -> BigQuery Sandbox
│   └── sql/
│       ├── 01_eda_queries.sql         # Consultas SQL del Análisis Exploratorio de Datos
│       └── 02_gold_views.sql          # Creación de vistas analíticas (10 clases y 4 macro-categorías)
│
├── 03_entrenamiento_colab/
│   ├── train_compare_cnns.ipynb       # Notebook principal GPU (ResNet50 vs EfficientNet-B0 + McNemar)
│   └── gradcam_explainability.py      # Módulo reutilizable para generación de mapas Grad-CAM
│
├── 04_inferencia_cambios/
│   ├── run_bitemporal_inference.ipynb # Inferencia en lote 2018/2025 -> BigQuery + precalculo Grad-CAM
│   └── export_visual_assets.py        # Generación de mosaicos RGB y figuras HD para Streamlit/reporte
│
├── 05_app_streamlit/
│   ├── app.py                         # Aplicación web interactiva ligera (4 pestañas)
│   ├── utils_bq.py                    # Cliente y consultas cacheadas a BigQuery Sandbox
│   ├── generar_tableros_bi_bq.py      # Generador reproducible de 3 paneles BI (300 DPI)
│   └── assets/                        # Mosaicos RGB web y PNGs precalculados de Grad-CAM (<15 MB)
│
├── docs/
│   └── arquitectura_pipeline.png      # Diagrama formal de arquitectura del sistema
│
└── reporte/
    ├── reporte.tex                    # Informe técnico en LaTeX (plantilla institucional UPIIT-IPN)
    └── figuras/                       # logoIPN.png, logoUPIIT.png, gráficas, Grad-CAM y capturas
```

### 10.2 Reglas de seguridad (`.gitignore` y `.env`)
Dado que el repositorio es público, el archivo `.gitignore` debe excluir obligatoriamente:
- Credenciales y secretos: `.env`, `*.json` (especialmente llaves de cuentas de servicio GCP), `service_account*.json`, `credentials/`, `.streamlit/secrets.toml`.
- Datos pesados y binarios generados: `data/`, `*.tif`, `*.tiff`, `*.jpg`, `*.parquet`, `*.zip`, `*.pth`, `*.pt`, `*.ckpt`.
- Excepciones explícitas de activos ligeros versionados: `!05_app_streamlit/assets/*.png`, `!reporte/figuras/*.png`, `!docs/*.png`.
- Entornos, cachés y temporales de LaTeX: `__pycache__/`, `.venv/`, `venv/`, `.ipynb_checkpoints/`, `reporte/*.aux`, `reporte/*.bbl`, `reporte/*.blg`, `reporte/*.log`, `reporte/*.out`, `reporte/*.toc`, `reporte/*.synctex.gz`.

Variables esperadas en `.env.example`:
```dotenv
GCP_PROJECT_ID=tu-proyecto-gcp-sandbox
BQ_DATASET=landcover_tlaxcala
GOOGLE_APPLICATION_CREDENTIALS=./credentials/gcp-key.json
DATA_LAKE_DIR=./data/BigData_Tlaxcala
```

### 10.3 Orden secuencial de ejecución (Pipeline reproducible)
1. **Configuración de nube (sin tarjeta):** Crear proyecto en Google Cloud en modo **BigQuery Sandbox**, crear dataset `landcover_tlaxcala` (ubicación `US`), generar cuenta de servicio con roles `BigQuery Data Editor` y `BigQuery Job User`, descargar su llave JSON a `./credentials/gcp-key.json` (excluida en `.gitignore`), crear la carpeta compartida `/BigData_Tlaxcala/` en Google Drive y configurar `.env`.
2. **Etapa 1 (Ingesta):** Ejecutar scripts en `01_ingesta_datalake/` para descargar EuroSAT RGB y las escenas Sentinel-2 L2A (2018 y 2025) y poblar la capa Bronze del Data Lake.
3. **Etapa 2 (Procesamiento y EDA):** Ejecutar scripts en `02_procesamiento_bq/` para generar los archivos Parquet, cargar `eurosat_metadata` y `tlaxcala_tiles` directamente en BigQuery Sandbox (`load_table_from_file`) y ejecutar `01_eda_queries.sql`.
4. **Etapa 3 (Modelado CNN):** Ejecutar `03_entrenamiento_colab/train_compare_cnns.ipynb` en Google Colab con GPU (montando Drive y descomprimiendo `EuroSAT_RGB.zip` en `/content/`); registrar métricas, matriz de confusión, prueba de McNemar y cargar las tablas Gold en BigQuery Sandbox.
5. **Etapa 4 (Inferencia bitemporal y precalculo visual):** Ejecutar `04_inferencia_cambios/run_bitemporal_inference.ipynb`, subir `bitemporal_predictions` a BigQuery Sandbox, ejecutar `02_gold_views.sql` y exportar los activos PNG ligeros a `05_app_streamlit/assets/`.
6. **Etapa 5 (Visualización BI y Geoespacial):** Ejecutar `05_app_streamlit/generar_tableros_bi_bq.py` para generar los 3 paneles ejecutivos BI en vivo desde BigQuery Sandbox y desplegar/ejecutar `05_app_streamlit/app.py` (4 pestañas).
7. **Etapa 6 (Documentación y Video):** Consolidar figuras, métricas, análisis de *domain shift* y capturas en `reporte/reporte.tex`, compilar el informe PDF, pulir `README.md` y grabar el video explicativo de 10 minutos.

---

## 11. Matriz de Cumplimiento con los Requisitos de la Materia

| Requisito de la rúbrica | Implementación en el proyecto | Evidencia entregable |
| :--- | :--- | :--- |
| **1. Ingesta y procesamiento inicial** | Descarga automatizada de EuroSAT RGB + Sentinel-2 L2A (STAC API), validación de integridad, calibración radiométrica, teselado $64 \times 64$ y exportación a Parquet. | Scripts en `01_ingesta_datalake/` y `02_procesamiento_bq/`, Data Lake (Bronze/Silver). |
| **2. Almacenamiento Big Data** | Data Lake compartido en Google Drive + **Google BigQuery Sandbox** (Data Warehouse columnar *serverless* con tablas clusterizadas y tipo `GEOGRAPHY`), justificado frente a Hadoop/Spark. | Tablas y vistas SQL en `landcover_tlaxcala` (`02_procesamiento_bq/sql/`). |
| **3. Análisis exploratorio (EDA)** | Consultas SQL en BigQuery sobre balance de clases, estadísticas RGB, integridad, duplicados y cobertura espacial de Tlaxcala. | `01_eda_queries.sql`, Panel BI 1 (`bi_panel1_eda_gobernanza.png`) y Pestaña 4 en Streamlit. |
| **4. Modelo predictivo y métricas** | Comparativa en PyTorch (Colab GPU) de `ResNet50` vs. `EfficientNet-B0`, métricas globales y por clase, matriz de confusión, prueba de McNemar, análisis de *domain shift* y Grad-CAM. | `03_entrenamiento_colab/`, tabla `model_evaluation_metrics` y `04_inferencia_cambios/`. |
| **5. Visualización o dashboard final** | Capa BI y Geoespacial Unificada en Python conectada en vivo a BigQuery Sandbox: 3 paneles ejecutivos BI (300 DPI) + App web interactiva en Streamlit de 4 pestañas (comparador 2018 vs. 2025, mapa Folium, Grad-CAM, analítica y EDA). | Paneles `bi_panel1..3` en `reporte/figuras/` y `docs/`, y código funcional en `05_app_streamlit/`. |
| **A) Informe técnico** | Documento en LaTeX con plantilla institucional UPIIT-IPN cubriendo las 7 secciones obligatorias + diagrama de arquitectura. | `reporte/reporte.tex` y PDF compilado. |
| **B) Repositorio en GitHub** | Carpetas numeradas y limpias, `README.md` reproducible, scripts de ingesta y `.gitignore` seguro. | `https://github.com/EdManu17/Big-Data-Proyecto-Final`. |
| **C) Video corto (10 min)** | Recorrido técnico del pipeline completo, comparativa de CNNs, demo en vivo de la capa BI en Python y la App Web Streamlit. | Enlace de video entregado. |