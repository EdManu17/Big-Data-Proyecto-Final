# Monitoreo Bitemporal de Cobertura de Suelo (LULC) en La Malinche y Tlaxcala (2018 vs. 2025)

**Pipeline Serverless de Big Data y Deep Learning Explicable con Sentinel-2 L2A, Apache Parquet, Google BigQuery Sandbox, PyTorch (GPU) y Visualización BI/Geoespacial en Python.**

---

## Información Académica

| Campo | Detalle |
| :--- | :--- |
| **Institución** | Instituto Politécnico Nacional (IPN) — Unidad Profesional Interdisciplinaria en Ingeniería Campus Tlaxcala (UPIIT) |
| **Programa** | Ingeniería en Inteligencia Artificial — Sexto Semestre (Parcial III) |
| **Asignatura** | Big Data |
| **Profesor** | Dr. Esaú Eliezer Escobar Juárez |
| **Equipo** | Eduardo Manuel Padilla Niño (`2024710147`) · Carlos Antonio López Prieto (`2024710132`) · Eliphelet Natanael Olvera Rodríguez (`2024710161`) |
| **Informe Técnico** | [`reporte/reporte.pdf`](reporte/reporte.pdf) (fuente en [`reporte/reporte.tex`](reporte/reporte.tex)) |
| **Guion de Presentación** | [`docs/GUION_VIDEO_10MIN.md`](docs/GUION_VIDEO_10MIN.md) |

---

## Arquitectura del Sistema

El proyecto implementa una **Arquitectura Medallón (*Bronze* → *Silver* → *Gold*)** de costo **$0** sin requisitos de facturación, separando almacenamiento de binarios satelitales, analítica SQL/geoespacial en **Google BigQuery Sandbox**, entrenamiento GPU en **Google Colab** y consumo BI/geoespacial en **Python**.

![Arquitectura Medallón Serverless de Big Data y Deep Learning](docs/arquitectura_pipeline.png)

### Decisiones clave de ingeniería
- **Lectura parcial COG vía STAC API (Microsoft Planetary Computer):** En lugar de descargar los *granules* completos de Sentinel-2 L2A (`3.705 GB` totales; `1.44 GB` en las 4 bandas requeridas), se consultan ventanas sobre el polígono de Tlaxcala (`586.29 km²`, cuadrícula `T14QNG`, `EPSG:32614`), reduciendo el almacenamiento local a **`49.46 MB`**.
- **Corrección radiométrica automatizada (`PB 05.11`):** La escena `2025-03-18` (`PB 05.11`) incorpora el desplazamiento oficial `+1000 DN` de ESA (`PB 04.00+`). El pipeline detecta el metadato y resta `-1000 DN` antes de escalar a RGB `uint8`, alineando 2025 (`R=84.93, G=71.40, B=51.15`) con 2018 (`PB 02.12`, `R=86.30, G=67.57, B=46.71`).
- **Compatibilidad estricta con Google BigQuery Sandbox:** Cargas idempotentes por lotes desde Apache Parquet (`load_table_from_file` + `WRITE_TRUNCATE`, sin sentencias DML) y consultas REST con `create_bqstorage_client=False` para evitar errores `403 bigquery.readsessions.create`.
- **Seguridad en repositorio público:** Exclusión estricta en `.gitignore` de `.env`, `credentials/`, `*.json`, `data/`, binarios pesados y temporales de LaTeX.

---

## Resumen Ejecutivo de Resultados

### 1. Capas Bronze y Silver (Ingesta, Parquet y EDA en BigQuery)

| Capa / Artefacto | Volumen / Filas | Verificación clave |
| :--- | :--- | :--- |
| `EuroSAT_RGB.zip` (Bronze) | `90.27 MB` (`27,000` imágenes) | 10 clases, `64×64×3` px, `0` corruptas, CRC válido |
| Sentinel-2 L2A `2018-03-03` (`PB 02.12`) | `24.77 MB` recortados (`0.08%` nubes) | Cuadrícula `T14QNG`, `EPSG:32614`, sin offset |
| Sentinel-2 L2A `2025-03-18` (`PB 05.11`) | `24.70 MB` recortados (`0.00%` nubes) | Corrección aplicada `-1000 DN` en capa Silver |
| `eurosat_metadata.parquet` (Silver) | `2.79 MB` (`27,000` filas, `-96.9%`) | `0` duplicados MD5, split `18,900 / 4,050 / 4,050` (`seed=42`) |
| `tlaxcala_tiles.parquet` (Silver) | `133.55 KB` (`2,802` filas) | `1,401` celdas pareadas 1:1 (`57,384.96 ha`), `geom` `GEOGRAPHY` |

### 2. Modelado Comparativo CNN (Google Colab GPU L4, Test $n = 4{,}050$)

| Arquitectura | Accuracy | F1-macro | Parámetros | Peso (MB) | Entreno (s) | Latencia (ms/img) | Selección |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ResNet50` | `98.94%` | `98.90%` | `23,528,522` | `90.06` | `1,034.52` | `0.833` | Referencia |
| **`EfficientNet-B0`** | **`99.01%`** | **`98.99%`** | **`4,020,358`** | **`15.62`** | **`718.01`** | **`0.597`** | **Ganador** |

- **Prueba pareada de McNemar ($\alpha = 0.05$):** $\chi^2 = 0.0851$, $p = 0.7705$ (ambos aciertan `3,985`, solo `ResNet50` acierta `22`, solo `EfficientNet-B0` acierta `25`, ambos fallan `18`) $\rightarrow$ **empate estadístico**. Se elige **`EfficientNet-B0`** por eficiencia superior (`5.9×` menos parámetros, `5.8×` menos peso y `1.4×` menor latencia).

### 3. Monitoreo Bitemporal Tlaxcala (2018 vs. 2025) y Hallazgo de *Domain Shift*

Sobre las **`1,401` celdas pareadas** (`57,384.96 ha`), BigQuery Gold (`v_deteccion_cambios`) detectó **`562` celdas con cambio fino en 10 clases** (`23,019.52 ha`, `40.11%`) y **`327` celdas con cambio estructural en 4 macro-categorías** (`13,393.92 ha`, `23.34%`: `1,074` sin cambio macro, `265` otra transición, `60` expansión urbana/industrial = `2,457.60 ha` y `2` pérdida forestal = `81.92 ha`).

| Macro-categoría ecológica | 2018 (celdas / ha) | 2025 (celdas / ha) | Balance neto ($\Delta$ ha) |
| :--- | :---: | :---: | :---: |
| `Bosque` | `2` (`81.92 ha`) | `0` (`0.00 ha`) | `-81.92 ha` (`-100.00%`) |
| `Urbano_Infraestructura` | `161` (`6,594.56 ha`) | `125` (`5,120.00 ha`) | `-1,474.56 ha` (`-22.36%`) |
| `Agricola_Vegetacion_Abierta` | `1,051` (`43,048.96 ha`) | `1,072` (`43,909.12 ha`) | `+860.16 ha` (`+2.00%`) |
| `Cuerpos_Agua` | `187` (`7,659.52 ha`) | `204` (`8,355.84 ha`) | `+696.32 ha` (`+9.09%`) |

> **Hallazgo científico central (*Domain Shift*):** La vista oficial `v_alertas_alta_confianza` ($\ge 0.80$) registró **`0` alertas** (confianza conjunta máxima en cambios = `0.7424` en la celda industrial `r016_c002`, media global = `0.4413`) y las laderas boscosas oscuras de La Malinche se desplazaron hacia `SeaLake` (`7,659.52 ha` en 2018 y `8,355.84 ha` en 2025). Esto responde a tres causas cuantificadas: (1) brecha radiométrica entre EuroSAT Sentinel-2 **L1C** europeo (dominante azul `B=103.98`) y Tlaxcala Sentinel-2 **L2A** de temporada seca (`B=46.71`), (2) diferencia espectral/topográfica entre bosque templado europeo y coníferas volcánicas en sombra, y (3) compresión de confianza Softmax causada por `label_smoothing=0.1`. A pesar de ello, Grad-CAM confirmó casos reales de expansión industrial sobre terreno agrícola (`r016_c002`, `r026_c018`).

---

## Vista Previa de los Paneles BI (Conectados en Vivo a BigQuery Sandbox)

### Panel BI 1 — EDA y Gobernanza del Dataset (`v_eda_clases`)
![Panel BI 1 - EDA y Gobernanza](docs/bi_panel1_eda_gobernanza.png)

### Panel BI 2 — Evaluación Comparativa de CNNs (`model_evaluation_metrics` + `v_matriz_confusion`)
![Panel BI 2 - Evaluacion CNN](docs/bi_panel2_evaluacion_cnn.png)

### Panel BI 3 — Monitoreo Territorial La Malinche–Tlaxcala (`v_deteccion_cambios`)
![Panel BI 3 - Monitoreo Tlaxcala](docs/bi_panel3_monitoreo_tlaxcala.png)

---

## Estructura del Repositorio

```text
Big-Data-Proyecto-Final/
├── README.md                                  # Documentación principal y guía de reproducción
├── PLANTEAMIENTO_PROYECTO.md                  # Especificación arquitectónica y metodológica
├── config.yaml                                # Parámetros globales (AOI, fechas, semillas, tablas BQ)
├── requirements.txt                           # Dependencias del pipeline completo
├── .env.example                               # Plantilla segura de variables de entorno
├── .gitignore                                 # Exclusión estricta de secretos, datos y temporales
│
├── 01_ingesta_datalake/
│   ├── 01_descargar_eurosat.py                # Descarga y validación de EuroSAT_RGB.zip
│   ├── 02_descargar_sentinel2_aoi.py          # Lectura parcial COG vía Planetary Computer STAC
│   └── 03_organizar_bronze.py                 # Auditoría de integridad Bronze -> JSON
│
├── 02_procesamiento_bq/
│   ├── 01_procesar_eurosat_parquet.py         # MD5, stats RGB, split 70/15/15 -> Parquet
│   ├── 02_teselar_tlaxcala_parquet.py         # Corrección PB 05.11 (-1000 DN), UTM 14N, grid 64x64
│   ├── 03_cargar_tablas_bigquery.py           # Carga batch Parquet -> BigQuery Sandbox (WRITE_TRUNCATE)
│   ├── 04_ejecutar_eda_bigquery.py            # Consultas EDA en vivo + generación de figuras EDA
│   ├── 05_empaquetar_para_colab.py            # Empaquetado limpio para sesión GPU en Colab
│   ├── 06_aplicar_gold_views.py               # Carga tablas Gold + creación de vistas SQL
│   └── sql/
│       ├── 01_eda_queries.sql                 # Consultas SQL del Análisis Exploratorio
│       └── 02_gold_views.sql                  # Vistas Gold (matriz confusión, cambios 10c/4m, alertas)
│
├── 03_entrenamiento_colab/
│   ├── train_compare_cnns.ipynb               # Entrenamiento ResNet50 vs. EfficientNet-B0 + McNemar
│   └── gradcam_explainability.py              # Módulo reutilizable Grad-CAM
│
├── 04_inferencia_cambios/
│   ├── run_bitemporal_inference.ipynb         # Inferencia 2018/2025 -> BigQuery + precalculo Grad-CAM
│   └── export_visual_assets.py                # Exportación de mosaicos RGB y figuras HD
│
├── 05_app_streamlit/
│   ├── app.py                                 # App web interactiva (4 pestañas conectadas a BigQuery)
│   ├── utils_bq.py                            # Cliente BigQuery Sandbox con soporte dual (.env/secrets)
│   ├── generar_tableros_bi_bq.py              # Generador reproducible de los 3 paneles BI (300 DPI)
│   ├── requirements.txt                       # Dependencias ligeras para Streamlit Community Cloud
│   └── assets/                                # Mosaicos RGB 2018/2025 + 240 PNGs Grad-CAM (12.86 MB)
│
├── docs/
│   ├── arquitectura_pipeline.png              # Diagrama de arquitectura del sistema
│   ├── bi_panel1_eda_gobernanza.png           # Panel Ejecutivo BI 1
│   ├── bi_panel2_evaluacion_cnn.png           # Panel Ejecutivo BI 2
│   ├── bi_panel3_monitoreo_tlaxcala.png       # Panel Ejecutivo BI 3
│   ├── generar_diagrama_arquitectura.py       # Script generador del diagrama de arquitectura
│   └── GUION_VIDEO_10MIN.md                   # Guion cronometrado de presentación (3 integrantes)
│
└── reporte/
    ├── reporte.tex                            # Informe técnico académico en LaTeX (UPIIT-IPN)
    ├── reporte.pdf                            # Informe técnico compilado final
    └── figuras/                               # 25 figuras y evidencias embebidas en el informe
```

---

## Guía de Reproducción Paso a Paso

### 1. Requisitos previos y configuración de entorno
1. Clonar el repositorio y crear un entorno virtual de Python 3.10+:
   ```bash
   git clone https://github.com/EdManu17/Big-Data-Proyecto-Final.git
   cd Big-Data-Proyecto-Final
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Configurar **Google BigQuery Sandbox** (sin tarjeta de crédito):
   - Crear un proyecto GCP y el dataset `landcover_tlaxcala` en ubicación `US`.
   - Crear una cuenta de servicio con roles `BigQuery Data Editor` y `BigQuery Job User`, descargar su llave JSON y guardarla en `./credentials/gcp-key.json` (excluida en `.gitignore`).
3. Copiar `.env.example` a `.env` y completar el ID de proyecto:
   ```dotenv
   GCP_PROJECT_ID=bigdata-tlaxcala-lulc
   BQ_DATASET=landcover_tlaxcala
   GOOGLE_APPLICATION_CREDENTIALS=./credentials/gcp-key.json
   DATA_LAKE_DIR=./data/BigData_Tlaxcala
   ```

### 2. Ejecución secuencial del pipeline
```bash
# Etapa 1 — Ingesta y auditoría Bronze
python 01_ingesta_datalake/01_descargar_eurosat.py
python 01_ingesta_datalake/02_descargar_sentinel2_aoi.py
python 01_ingesta_datalake/03_organizar_bronze.py

# Etapa 2 — Procesamiento Silver (Parquet), carga a BigQuery Sandbox y EDA
python 02_procesamiento_bq/01_procesar_eurosat_parquet.py
python 02_procesamiento_bq/02_teselar_tlaxcala_parquet.py
python 02_procesamiento_bq/03_cargar_tablas_bigquery.py
python 02_procesamiento_bq/04_ejecutar_eda_bigquery.py
python 02_procesamiento_bq/05_empaquetar_para_colab.py
```

- **Etapa 3 (Google Colab GPU):** Subir el paquete a Google Drive (`/BigData_Tlaxcala/`) y ejecutar `03_entrenamiento_colab/train_compare_cnns.ipynb` para entrenar `ResNet50` y `EfficientNet-B0`, calcular McNemar y generar mapas Grad-CAM en EuroSAT.
- **Etapa 4 (Inferencia Bitemporal y Capa Gold):** Ejecutar `04_inferencia_cambios/run_bitemporal_inference.ipynb` en Colab, descargar los Parquets Gold y activos Grad-CAM, y aplicar las vistas SQL en BigQuery Sandbox:
  ```bash
  python 02_procesamiento_bq/06_aplicar_gold_views.py
  ```

### 3. Visualización BI y Aplicación Web en Streamlit (Etapa 5)
```bash
# Regenerar los 3 paneles ejecutivos BI (300 DPI) en vivo desde BigQuery Sandbox
python 05_app_streamlit/generar_tableros_bi_bq.py

# Lanzar la aplicación interactiva de 4 pestañas
streamlit run 05_app_streamlit/app.py
```

> **Despliegue en Streamlit Community Cloud:** Configurar el archivo principal como `05_app_streamlit/app.py` (usando `05_app_streamlit/requirements.txt`) y pegar el contenido del JSON de la cuenta de servicio en `Secrets` bajo la sección `[gcp_service_account]`.

### 4. Compilación del informe técnico LaTeX (Etapa 6)
```bash
cd reporte
pdflatex -interaction=nonstopmode reporte.tex
pdflatex -interaction=nonstopmode reporte.tex
```
