# Guion Cronometrado de Presentación — Video de 10 Minutos

**Proyecto:** Sistema Big Data en la Nube para Clasificación de Cobertura de Suelo (LULC) y Detección Bitemporal de Cambios Territoriales en La Malinche y Tlaxcala (2018 vs. 2025)  
**Institución:** UPIIT — IPN | Ingeniería en Inteligencia Artificial (6.° Semestre — Big Data)  
**Duración total objetivo:** `10:00` minutos (reparto equilibrado entre los 3 integrantes)

## Reparto de Bloques

| Bloque | Tiempo | Duración | Integrante responsable | Enfoque principal |
| :--- | :---: | :---: | :--- | :--- |
| **Bloque 1** | `0:00 – 3:15` | `3 min 15 s` | **Eduardo Manuel Padilla Niño** | Problema territorial, arquitectura Medallón, ingesta COG/STAC, corrección `PB 05.11` y EDA en BigQuery Sandbox |
| **Bloque 2** | `3:15 – 6:30` | `3 min 15 s` | **Carlos Antonio López Prieto** | Entrenamiento GPU L4 en Colab, comparativa `EfficientNet-B0` vs. `ResNet50`, prueba de McNemar y Grad-CAM |
| **Bloque 3** | `6:30 – 10:00` | `3 min 30 s` | **Eliphelet Natanael Olvera Rodríguez** | Demo en vivo de Streamlit (4 pestañas), análisis del hallazgo de *Domain Shift* en Tlaxcala y conclusiones |

> **Preparación antes de grabar:**
> 1. Tener abiertas en el navegador o escritorio, listas en orden: (a) `reporte/reporte.pdf` (portada y arquitectura), (b) `docs/arquitectura_pipeline.png`, (c) Consola de Google BigQuery (`bigdata-tlaxcala-lulc.landcover_tlaxcala`) o `docs/bi_panel1_eda_gobernanza.png`, (d) `docs/bi_panel2_evaluacion_cnn.png` y `reporte/figuras/gradcam_eurosat_ejemplos.png`, (e) la aplicación Streamlit corriendo en vivo (`streamlit run 05_app_streamlit/app.py`) ya cargada para evitar tiempos de espera de caché.
> 2. Mantener un ritmo natural (aprox. 135–145 palabras por minuto) sin leer de corrido; señalar con el cursor las cifras en pantalla mientras se explican.

---

## Bloque 1 (`0:00 – 3:15`) — Eduardo Manuel Padilla Niño
**Objetivo:** Plantear el problema real en Tlaxcala, justificar la arquitectura *serverless* y demostrar la ingeniería de datos en las capas Bronze y Silver.

### `0:00 – 0:45` | Introducción, equipo y planteamiento territorial
- **En pantalla:** Portada de `reporte/reporte.pdf` y luego `reporte/figuras/streamlit_tab1_comparador1.png` (deslizador de La Malinche y Tlaxcala).
- **Guion:**
  > "Hola, somos el equipo integrado por Eduardo Manuel Padilla Niño, Carlos Antonio López Prieto y Eliphelet Natanael Olvera Rodríguez, de sexto semestre de Ingeniería en Inteligencia Artificial en la UPIIT del IPN. En este proyecto desarrollamos un pipeline completo de Big Data y Deep Learning para monitorear cambios en la cobertura de suelo entre 2018 y 2025 sobre las faldas oeste y suroeste del Parque Nacional La Malinche y el cinturón urbano-agrícola de Tlaxcala: un polígono de 586.29 kilómetros cuadrados que abarca municipios como Chiautempan, Tlaxcala, Tetlanohcan, Teolocholco y San Pablo del Monte. Aquí convergen dos presiones territoriales claras: la degradación de la cobertura forestal del volcán y el avance urbano-industrial sobre suelo agrícola."

### `0:45 – 1:45` | Arquitectura Medallón *Serverless* y justificación técnica
- **En pantalla:** Abrir `docs/arquitectura_pipeline.png` a pantalla completa y recorrer de arriba hacia abajo con el cursor (Bronze → Silver → BigQuery → Colab GPU → Gold/Python).
- **Guion:**
  > "Para resolver este monitoreo de forma reproducible y a costo cero diseñamos una arquitectura Medallón *serverless* en la nube en lugar de levantar un clúster local de Hadoop. BigQuery Sandbox nos da el mismo paradigma distribuido —separando el almacenamiento *Colossus* del motor paralelo *Dremel*— pero sin administrar nodos ni replicación manual. Además, desacoplamos los archivos binarios pesados en nuestro Data Lake de Google Drive, los metadatos y geometrías `GEOGRAPHY` en Apache Parquet dentro de BigQuery, y el entrenamiento profundo en GPU dentro de Google Colab. Todas las cargas a BigQuery se hacen por lotes con `WRITE_TRUNCATE` sin DML y las lecturas desactivan la Storage Read API (`create_bqstorage_client=False`) para garantizar compatibilidad total con Sandbox."

### `1:45 – 3:15` | Capas Bronze y Silver: COG, corrección `PB 05.11` y EDA en BigQuery
- **En pantalla:** Mostrar `reporte/figuras/eda_tlaxcala_calibracion_rgb.png` y cambiar a `docs/bi_panel1_eda_gobernanza.png` (Panel BI 1).
- **Guion:**
  > "En la capa Bronze ingerimos dos fuentes del mismo sensor Sentinel-2 a 10 metros por píxel: el dataset etiquetado EuroSAT RGB —90.27 megabytes, 27 mil imágenes en 10 clases con cero archivos corruptos— y dos escenas reales de Tlaxcala descargadas vía API STAC de Microsoft Planetary Computer en temporada seca: 3 de marzo de 2018 con 0.08% de nubes y 18 de marzo de 2025 con 0.00% de nubes. Aprovechando la lectura parcial en la nube con *Cloud Optimized GeoTIFF*, redujimos 1.44 gigabytes de bandas brutas —más de 3.7 gigabytes en granules completos— a apenas 49.46 megabytes recortados al área de interés.
  > Durante la auditoría detectamos un reto real de teledetección: la escena 2025 pertenece al *Processing Baseline* 05.11, que agrega un offset radiométrico oficial de más mil niveles digitales respecto al baseline 02.12 de 2018. En nuestra capa Silver automatizamos la resta de menos mil antes de normalizar y teselar en una malla exacta de 64 por 64 píxeles en UTM Zona 14N. Como se ve en estas distribuciones, las medias RGB de 2018 y 2025 quedaron alineadas en 1,401 celdas pareadas uno a uno —57,384.96 hectáreas— almacenadas en `tlaxcala_tiles.parquet` con apenas 133.55 kilobytes, mientras `eurosat_metadata.parquet` bajó a 2.79 megabytes con cero duplicados MD5 y partición estratificada 70/15/15. Finalmente, el EDA en BigQuery anticipó una señal clave: en EuroSAT predomina el canal azul con media 103.98, mientras que en Tlaxcala seca baja a 46.71. Cedo la palabra a Carlos para el modelado."

---

## Bloque 2 (`3:15 – 6:30`) — Carlos Antonio López Prieto
**Objetivo:** Explicar el rigor experimental del entrenamiento CNN, la selección estadística del modelo ganador con McNemar y la verificación visual con Grad-CAM.

### `3:15 – 4:15` | Protocolo experimental en PyTorch + Google Colab GPU
- **En pantalla:** Mostrar brevemente `03_entrenamiento_colab/train_compare_cnns.ipynb` (sección de hiperparámetros/DataLoader) y luego `reporte/figuras/modelo_curvas_entrenamiento.png`.
- **Guion:**
  > "Gracias, Eduardo. Para la Etapa 3 desacoplamos el cómputo de entrenamiento en una GPU NVIDIA L4 de Google Colab utilizando PyTorch y la librería `timm`. Para eliminar cuellos de botella de lectura desde Google Drive, el notebook copia el ZIP de EuroSAT al disco SSD efímero de Colab antes de entrenar. Respetamos exactamente la partición estratificada de BigQuery: 18,900 imágenes para entrenamiento, 4,050 para validación y 4,050 completamente aisladas para prueba. Redimensionamos los parches de 64 por 64 a 224 por 224 y aplicamos *Data Augmentation* invariante a vistas satelitales —volteos, rotaciones de 90 grados y ligeros ajustes de color— únicamente sobre entrenamiento. Bajo los mismos hiperparámetros —AdamW, `CosineAnnealingLR`, `label_smoothing=0.1`, precisión mixta AMP y parada temprana— comparamos dos arquitecturas preentrenadas: `ResNet50` como arquitectura residual clásica y `EfficientNet-B0` como arquitectura moderna compacta."

### `4:15 – 5:30` | Comparativa cuantitativa y prueba estadística de McNemar
- **En pantalla:** Mostrar `docs/bi_panel2_evaluacion_cnn.png` (Panel BI 2) y luego `reporte/figuras/modelo_matrices_confusion.png`.
- **Guion:**
  > "En el conjunto de prueba de 4,050 imágenes ambos modelos alcanzaron resultados sobresalientes y muy cercanos: `EfficientNet-B0` logró 99.01% de exactitud y 98.99% de F1-macro, frente a 98.94% de exactitud y 98.90% de F1-macro de `ResNet50`. Para no elegir el modelo por una diferencia aparente de siete centésimas, aplicamos la prueba pareada de McNemar sobre las mismas 4,050 imágenes: ambos modelos acertaron 3,985 imágenes, fallaron en 18, solo `ResNet50` acertó 22 y solo `EfficientNet-B0` acertó 25. Esto arrojó un estadístico chi-cuadrado de 0.0851 con valor p de 0.7705, confirmando un empate estadístico. Bajo nuestro criterio de ingeniería, seleccionamos `EfficientNet-B0` para producción porque requiere casi 6 veces menos parámetros —4.02 millones frente a 23.53 millones—, pesa 5.8 veces menos en disco —15.62 frente a 90.06 megabytes— y es 1.4 veces más rápido en inferencia con 0.597 milisegundos por imagen. Como se ve en la matriz de confusión, todas las clases superan 97.7% de F1 y los pocos errores residuales ocurren entre cultivos anuales, permanentes y vegetación herbácea."

### `5:30 – 6:30` | Explicabilidad visual con Grad-CAM
- **En pantalla:** Mostrar `reporte/figuras/gradcam_eurosat_ejemplos.png` y luego `reporte/figuras/cambios_ejemplos_gradcam_tlaxcala.png`.
- **Guion:**
  > "Para verificar que la red no estuviera tomando decisiones por artefactos de fondo, integramos mapas de explicabilidad Grad-CAM sobre la capa `conv_head` de `EfficientNet-B0`. En los aciertos de EuroSAT vemos que el modelo atiende con precisión a la traza urbana en `Residential`, las techumbres en `Industrial`, la línea de carretera en `Highway` y los surcos en `AnnualCrop`. Cuando llevamos esta misma explicabilidad a Tlaxcala, los casos reales de expansión industrial como la celda `r016_c002` muestran claramente cómo en 2018 el foco está en parcelas agrícolas y en 2025 se concentra exactamente sobre las nuevas naves industriales de techo blanco, con 90.1% de confianza en 2025. Sin embargo, en las filas superiores también observamos algo fundamental en las laderas del volcán, que Eliphelet nos va a mostrar ahora en vivo dentro de la aplicación."

---

## Bloque 3 (`6:30 – 10:00`) — Eliphelet Natanael Olvera Rodríguez
**Objetivo:** Demostrar la aplicación web en Streamlit conectada en vivo a BigQuery Sandbox (las 4 pestañas), explicar con rigor científico el hallazgo de *Domain Shift* y cerrar con conclusiones y trabajo futuro.

### `6:30 – 8:20` | Demo en vivo de Streamlit (las 4 pestañas conectadas a BigQuery)
- **En pantalla:** Navegador con `http://localhost:8501` (`05_app_streamlit/app.py`). Recorrer las 4 pestañas en orden con calma:
  1. **Pestaña 1 (`6:30 – 7:05`):** Arrastrar suavemente el deslizador 2018 vs. 2025 sobre La Malinche y bajar al mapa `Folium` (`v_deteccion_cambios`), haciendo clic en un punto naranja (`Expansión Urbana/Industrial`) para mostrar el *pop-up*.
  2. **Pestaña 2 (`7:05 – 7:35`):** Seleccionar la celda `r016_c002` (o `r016_c003`) para enseñar los parches 2018/2025, mapas Grad-CAM precalculados (240 PNGs ligeros en `12.86 MB`) y gráficas Softmax Top-3.
  3. **Pestaña 3 (`7:35 – 8:00`):** Cambiar el selector entre 4 macro-categorías y 10 clases EuroSAT, mostrar la matriz de transición en hectáreas, el bloque de McNemar y el botón de exportación CSV de cambios estructurales.
  4. **Pestaña 4 (`8:00 – 8:20`):** Abrir la Pestaña 4 (`EDA y Gobernanza del Dataset`) consultando en vivo `v_eda_clases`, señalando los KPIs (`27,000` imágenes, `0` duplicados MD5, `100%` integridad), el gráfico de splits y el perfil RGB.
- **Guion:**
  > "Muchas gracias, Carlos. Para cerrar el pipeline reemplazamos herramientas manuales por una capa BI y geoespacial 100% reproducible en Python conectada en vivo a BigQuery Sandbox. Aquí vemos nuestra aplicación en Streamlit. En la Pestaña 1 tenemos los KPIs en vivo sobre las 57,384.96 hectáreas monitoreadas y el comparador satelital deslizable 2018 frente a 2025, donde se aprecia la consistencia radiométrica que logramos tras corregir el baseline 05.11. Debajo, el mapa interactivo en `Folium` consulta `v_deteccion_cambios` para inspeccionar los 327 cambios macro-ecológicos detectados, incluyendo las 60 celdas de expansión urbana e industrial.
  > En la Pestaña 2 podemos auditar cualquiera de las 60 celdas prioritarias con sus mapas Grad-CAM precalculados y sus probabilidades Top-3 en tiempo real, manteniendo la aplicación por debajo de 1 gigabyte de RAM. En la Pestaña 3 consultamos en vivo las vistas Gold de BigQuery: el usuario puede alternar entre 4 macro-categorías y 10 clases, explorar la matriz de transición en hectáreas, revisar la comparativa de McNemar y descargar la tabla filtrada en CSV. Y en la Pestaña 4 auditamos en vivo la vista `v_eda_clases` de la capa Silver con el balance estratificado, la unicidad MD5 y el perfil RGB completo."

### `8:20 – 9:20` | Hallazgo científico central: *Domain Shift* en Tlaxcala
- **En pantalla:** Mostrar `docs/bi_panel3_monitoreo_tlaxcala.png` (Panel BI 3), señalando el histograma de confianza conjunta con la línea punteada roja en `0.80` y la matriz $4 \times 4$.
- **Guion:**
  > "Ahora bien, el hallazgo científico más valioso de nuestro proyecto surge al analizar críticamente la capa Gold en lugar de aceptar las predicciones sin cuestionarlas. Como muestra el histograma del Panel BI 3, la vista oficial `v_alertas_alta_confianza` con umbral mayor o igual a 0.80 registró cero alertas: la confianza conjunta máxima en cambios fue 0.7424 y la media global fue 0.4413. Al mismo tiempo, la red clasificó alrededor de 8 mil hectáreas de laderas volcánicas oscuras como `SeaLake` y subestimó `Bosque`.
  > Este comportamiento se explica por un *domain shift* claro y cuantificado en tres factores: primero, la brecha radiométrica entre EuroSAT —Sentinel-2 Nivel-1C europeo con dominante azul de 103.98 por dispersión atmosférica— y Tlaxcala —Nivel-2A corregido atmosféricamente en temporada seca con azul en 46.71—; segundo, la diferencia entre bosques templados europeos planos y coníferas volcánicas con fuerte sombra topográfica en La Malinche; y tercero, el efecto de `label_smoothing=0.1`, que comprime el techo de probabilidades Softmax por debajo de 0.90 incluso en aciertos claros."

### `9:20 – 10:00` | Conclusiones y trabajo futuro
- **En pantalla:** Volver brevemente a `reporte/reporte.pdf` (Sección 7 Conclusiones) o al repositorio de GitHub `EdManu17/Big-Data-Proyecto-Final`.
- **Guion:**
  > "En conclusión, demostramos que es totalmente viable operar un sistema completo de Big Data satelital y Deep Learning en la nube a costo cero, desde lectura parcial COG hasta vistas geoespaciales en BigQuery y visualización explicable en Python. También evidenciamos que lograr 99% de exactitud en un benchmark europeo no basta para transferirlo en frío a otro ecosistema. Como trabajo futuro inmediato, proponemos hacer *fine-tuning* con muestras locales etiquetadas en Sentinel-2 L2A, incorporar bandas infrarrojas NIR y SWIR junto con índices NDVI y NDWI para eliminar la confusión entre coníferas en sombra y agua, y aplicar calibración de temperatura sobre Softmax. Todo el código, el informe en LaTeX y los paneles reproducibles están documentados en nuestro repositorio de GitHub. Muchas gracias por su atención."

---

## Banco de Respuestas Rápidas para Preguntas Difíciles del Profesor

### 1. ¿Por qué no montaron un clúster local de Hadoop/HDFS o Spark para cumplir con Big Data?
> "Un clúster local en laptops introduce sobrecarga de infraestructura (SSH, replicación manual, cuello de botella de RAM) sin aportar mejor escalabilidad real. **Google BigQuery Sandbox** implementa exactamente la misma arquitectura distribuida —almacenamiento distribuido *Colossus* + formato columnar *Capacitor* + motor paralelo *Dremel*— en modalidad *serverless* y a costo $0. Además, procesamos más de 365 millones de valores de píxel y redujimos 3.705 GB de granules Sentinel-2 a 49.46 MB vía COG y 2.79 MB en Parquet Snappy, dejando un pipeline SQL que escala sin cambios de código desde Tlaxcala hasta todo México."

### 2. ¿Por qué su vista `v_alertas_alta_confianza` ($\ge 80\%$) devolvió `0` alertas? ¿Falló el modelo?
> "No falló el entrenamiento —el modelo obtuvo `99.01%` de exactitud en EuroSAT—; lo que demostró es un fenómeno real de **desplazamiento de dominio (*domain shift*)** al transferir en *zero-shot* un clasificador entrenado en Sentinel-2 **L1C** europeo (azul medio `103.98`) a Sentinel-2 **L2A** de temporada seca en Tlaxcala (azul medio `46.71`), sumado al suavizado `label_smoothing=0.1` que comprime las probabilidades Softmax y a la exigencia estricta de confianza conjunta $\min(p_{2018}, p_{2025}) \ge 0.80$. La evidencia positiva es que en cambios de alto contraste estructural, como la celda industrial `r016_c002`, alcanzó `0.7424` de confianza conjunta y Grad-CAM validó visualmente las nuevas naves industriales."

### 3. ¿Cómo detectaron y corrigieron el problema del baseline `PB 05.11` en Sentinel-2?
> "En la auditoría de la capa Bronze (`03_organizar_bronze.py`) comparamos los metadatos STAC y las medias digitales brutas de ambas fechas: 2018 (`PB 02.12`) tenía medias entre `553` y `1021 DN`, mientras 2025 (`PB 05.11`) saltaba a `1606`–`2006 DN` por el offset oficial `+1000 DN` introducido por la ESA desde `PB 04.00`. En `02_teselar_tlaxcala_parquet.py` leímos automáticamente `s2:processing_baseline` y aplicamos `-1000 DN` antes de escalar a `uint8`, verificando en BigQuery que las distribuciones finales quedaron alineadas (`R: 86.30 vs 84.93`, `G: 67.57 vs 71.40`, `B: 46.71 vs 51.15`)."

### 4. ¿Por qué eligieron `EfficientNet-B0` sobre `ResNet50` si la diferencia en Accuracy fue solo `0.07%`?
> "Precisamente porque la prueba pareada de **McNemar** ($\chi^2 = 0.0851$, $p = 0.7705 \ge 0.05$) demostró que la diferencia de `0.07%` no es estadísticamente significativa: ambos modelos tienen capacidad predictiva equivalente. Ante un empate estadístico, en ingeniería de producción elegimos la arquitectura más eficiente: `EfficientNet-B0` tiene **5.9× menos parámetros** (`4.02M` vs. `23.53M`), pesa **5.8× menos** (`15.62 MB` vs. `90.06 MB`), entrenó **30.6% más rápido** y redujo la latencia de inferencia **1.4×** (`0.597` vs. `0.833 ms/img`)."
