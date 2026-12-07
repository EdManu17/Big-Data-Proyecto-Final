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
**Objetivo:** Plantear el problema real en Tlaxcala, justificar la arquitectura *serverless* y mostrar cómo construimos las capas Bronze y Silver.

### `0:00 – 0:45` | Introducción, equipo y planteamiento territorial
- **En pantalla:** Portada de `reporte/reporte.pdf` y luego `reporte/figuras/streamlit_tab1_comparador1.png` (deslizador de La Malinche y Tlaxcala).
- **Guion:**
  > "Hola, somos Eduardo Manuel Padilla Niño, Carlos Antonio López Prieto y Eliphelet Natanael Olvera Rodríguez, de sexto semestre de Ingeniería en Inteligencia Artificial en la UPIIT del IPN. En este proyecto construimos un sistema completo de Big Data y Deep Learning para detectar cambios en la cobertura de suelo entre 2018 y 2025 sobre las laderas oeste y suroeste del Parque Nacional La Malinche y el cinturón urbano-agrícola de Tlaxcala. Hablamos de un polígono de 586.29 kilómetros cuadrados que abarca municipios como Chiautempan, Tlaxcala, Tetlanohcan, Teolocholco y San Pablo del Monte, donde conviven dos presiones territoriales claras: el deterioro del bosque en el volcán y el avance urbano e industrial sobre terrenos agrícolas."

### `0:45 – 1:45` | Arquitectura Medallón *Serverless* y justificación técnica
- **En pantalla:** Abrir `docs/arquitectura_pipeline.png` a pantalla completa y recorrer de arriba hacia abajo con el cursor (Bronze → Silver → BigQuery → Colab GPU → Gold/Python).
- **Guion:**
  > "Para resolver este monitoreo de forma reproducible y sin gastar un solo peso, diseñamos una arquitectura Medallón *serverless* en la nube en lugar de levantar un clúster local de Hadoop. Google BigQuery Sandbox nos da exactamente el mismo procesamiento distribuido —separando el almacenamiento *Colossus* del motor paralelo *Dremel*—, pero sin administrar nodos ni replicación manual. Además, separamos los archivos binarios pesados en Google Drive, los metadatos y geometrías `GEOGRAPHY` en Apache Parquet dentro de BigQuery, y el entrenamiento profundo en GPU dentro de Google Colab. Todas las cargas a BigQuery se hacen por lotes con `WRITE_TRUNCATE`, sin usar DML, y en las lecturas desactivamos la Storage Read API con `create_bqstorage_client=False` para mantener compatibilidad total con Sandbox."

### `1:45 – 3:15` | Capas Bronze y Silver: COG, corrección `PB 05.11` y EDA en BigQuery
- **En pantalla:** Mostrar `reporte/figuras/eda_tlaxcala_calibracion_rgb.png` y cambiar a `docs/bi_panel1_eda_gobernanza.png` (Panel BI 1).
- **Guion:**
  > "En la capa Bronze descargamos dos fuentes del mismo sensor Sentinel-2 a 10 metros por píxel: primero el dataset etiquetado EuroSAT RGB —90.27 megabytes, 27 mil imágenes en 10 clases y cero archivos corruptos— y luego dos escenas reales de Tlaxcala vía la API STAC de Microsoft Planetary Computer en temporada seca: el 3 de marzo de 2018 con 0.08% de nubes y el 18 de marzo de 2025 con 0.00% de nubes. Al aprovechar la lectura parcial por ventanas con *Cloud Optimized GeoTIFF*, bajamos 1.44 gigabytes de bandas brutas —más de 3.7 gigabytes en escenas completas— a solo 49.46 megabytes recortados a nuestra área de estudio.
  > Durante la revisión de datos nos topamos con un reto real de teledetección: la escena de 2025 viene en el *Processing Baseline* 05.11, que suma un desplazamiento radiométrico oficial de más mil niveles digitales respecto al baseline 02.12 de 2018. En nuestra capa Silver automatizamos la resta de menos mil antes de escalar a RGB y cortar ambos años en la misma cuadrícula de 64 por 64 píxeles en UTM Zona 14N. Como se ve en pantalla, las medias RGB de 2018 y 2025 quedaron alineadas en 1,401 celdas pareadas uno a uno —57,384.96 hectáreas— guardadas en `tlaxcala_tiles.parquet` con solo 133.55 kilobytes, mientras `eurosat_metadata.parquet` bajó a 2.79 megabytes con cero duplicados MD5 y partición estratificada 70/15/15. Además, el EDA en BigQuery nos dio una pista clave desde el inicio: en EuroSAT domina el canal azul con media 103.98, mientras que en Tlaxcala seca cae a 46.71. Le paso la palabra a Carlos para el modelado."

---

## Bloque 2 (`3:15 – 6:30`) — Carlos Antonio López Prieto
**Objetivo:** Explicar el experimento de entrenamiento CNN, cómo elegimos el modelo ganador con McNemar y qué nos mostraron los mapas Grad-CAM.

### `3:15 – 4:15` | Protocolo experimental en PyTorch + Google Colab GPU
- **En pantalla:** Mostrar brevemente `03_entrenamiento_colab/train_compare_cnns.ipynb` (sección de hiperparámetros/DataLoader) y luego `reporte/figuras/modelo_curvas_entrenamiento.png`.
- **Guion:**
  > "Gracias, Eduardo. Para la Etapa 3 llevamos el entrenamiento a una GPU NVIDIA L4 en Google Colab usando PyTorch y la librería `timm`. Para evitar lecturas lentas desde Google Drive, el notebook copia el ZIP de EuroSAT al disco SSD local de Colab antes de empezar. Respetamos exactamente la partición estratificada de BigQuery: 18,900 imágenes para entrenamiento, 4,050 para validación y 4,050 completamente aisladas para prueba. Redimensionamos cada parche de 64 por 64 a 224 por 224 y aplicamos aumentación de datos pensada para imágenes satelitales —volteos, rotaciones de 90 grados y ajustes suaves de color— solo en entrenamiento. Bajo los mismos hiperparámetros —AdamW, `CosineAnnealingLR`, `label_smoothing=0.1`, precisión mixta AMP y parada temprana— comparamos dos arquitecturas preentrenadas: `ResNet50` como referencia clásica y `EfficientNet-B0` como alternativa compacta."

### `4:15 – 5:30` | Comparativa cuantitativa y prueba estadística de McNemar
- **En pantalla:** Mostrar `docs/bi_panel2_evaluacion_cnn.png` (Panel BI 2) y luego `reporte/figuras/modelo_matrices_confusion.png`.
- **Guion:**
  > "Sobre las 4,050 imágenes de prueba, ambos modelos lograron resultados muy altos y muy parejos: `EfficientNet-B0` obtuvo 99.01% de exactitud y 98.99% de F1-macro, frente a 98.94% de exactitud y 98.90% de F1-macro de `ResNet50`. Para no decidir por una diferencia mínima de siete centésimas, aplicamos la prueba pareada de McNemar sobre las mismas 4,050 imágenes: ambos acertaron en 3,985, fallaron juntos en 18, solo `ResNet50` acertó 22 y solo `EfficientNet-B0` acertó 25. Eso dio un chi-cuadrado de 0.0851 y un valor p de 0.7705, confirmando un empate estadístico. Por eso elegimos `EfficientNet-B0` para producción: usa casi 6 veces menos parámetros —4.02 millones frente a 23.53 millones—, pesa 5.8 veces menos en disco —15.62 frente a 90.06 megabytes— y es 1.4 veces más rápido en inferencia con 0.597 milisegundos por imagen. Como muestra la matriz de confusión, todas las clases pasan de 97.7% de F1 y los pocos errores ocurren entre cultivos anuales, permanentes y vegetación herbácea."

### `5:30 – 6:30` | Explicabilidad visual con Grad-CAM
- **En pantalla:** Mostrar `reporte/figuras/gradcam_eurosat_ejemplos.png` y luego `reporte/figuras/cambios_ejemplos_gradcam_tlaxcala.png`.
- **Guion:**
  > "Para asegurarnos de que el modelo mirara rasgos reales y no ruido de fondo, generamos mapas Grad-CAM sobre la capa `conv_head` de `EfficientNet-B0`. En EuroSAT vemos que la red enfoca con claridad las manzanas urbanas en `Residential`, las techumbres en `Industrial`, el trazo recto de la carretera en `Highway` y los surcos en `AnnualCrop`. Cuando llevamos Grad-CAM a Tlaxcala, casos reales de expansión industrial como la celda `r016_c002` muestran cómo en 2018 la atención estaba en parcelas agrícolas y en 2025 se centra justo sobre las nuevas naves industriales de techo blanco, con 90.1% de confianza en 2025. Sin embargo, en las filas superiores también apareció algo muy revelador sobre las laderas del volcán, que Eliphelet nos va a mostrar ahora en vivo dentro de la aplicación."

---

## Bloque 3 (`6:30 – 10:00`) — Eliphelet Natanael Olvera Rodríguez
**Objetivo:** Mostrar la aplicación en Streamlit conectada en vivo a BigQuery Sandbox (las 4 pestañas), explicar con claridad el hallazgo de *Domain Shift* y cerrar con conclusiones y trabajo futuro.

### `6:30 – 8:20` | Demo en vivo de Streamlit (las 4 pestañas conectadas a BigQuery)
- **En pantalla:** Navegador con `http://localhost:8501` (`05_app_streamlit/app.py`). Recorrer las 4 pestañas en orden con calma:
  1. **Pestaña 1 (`6:30 – 7:05`):** Arrastrar suavemente el deslizador 2018 vs. 2025 sobre La Malinche y bajar al mapa `Folium` (`v_deteccion_cambios`), haciendo clic en un punto naranja (`Expansión Urbana/Industrial`) para mostrar el *pop-up*.
  2. **Pestaña 2 (`7:05 – 7:35`):** Seleccionar la celda `r016_c002` (o `r016_c003`) para enseñar los parches 2018/2025, mapas Grad-CAM precalculados (240 PNGs + 2 mosaicos en `12.35 MB`) y gráficas Softmax Top-3.
  3. **Pestaña 3 (`7:35 – 8:00`):** Cambiar el selector entre 4 macro-categorías y 10 clases EuroSAT, mostrar la matriz de transición en hectáreas, el bloque de McNemar y el botón de exportación CSV de cambios estructurales.
  4. **Pestaña 4 (`8:00 – 8:20`):** Abrir la Pestaña 4 (`EDA y Gobernanza del Dataset`) consultando en vivo `v_eda_clases`, señalando los KPIs (`27,000` imágenes, `0` duplicados MD5, `100%` integridad), el gráfico de splits y el perfil RGB.
- **Guion:**
  > "Muchas gracias, Carlos. Para cerrar el flujo construimos una capa de visualización BI y geoespacial 100% en Python conectada en vivo a BigQuery Sandbox. Aquí vemos nuestra aplicación en Streamlit. En la Pestaña 1 tenemos los indicadores en vivo sobre las 57,384.96 hectáreas monitoreadas y el deslizador 2018 frente a 2025, donde se nota la consistencia de color que logramos tras corregir el baseline 05.11. Debajo, el mapa interactivo en `Folium` consulta `v_deteccion_cambios` para recorrer los 327 cambios macro-ecológicos detectados, incluidas las 60 celdas de expansión urbana e industrial.
  > En la Pestaña 2 podemos revisar cualquiera de las 60 celdas prioritarias con sus mapas Grad-CAM precalculados y sus probabilidades Top-3 en tiempo real; al precalcular estos activos —12.35 megabytes en total— la aplicación corre muy ligera y por debajo de 1 gigabyte de RAM. En la Pestaña 3 consultamos en vivo las vistas Gold: podemos alternar entre 4 macro-categorías y 10 clases, revisar la matriz de transición en hectáreas, consultar la prueba de McNemar y bajar la tabla filtrada en CSV. Y en la Pestaña 4 auditamos en vivo la vista `v_eda_clases` con el control de calidad del dataset: balance estratificado, cero duplicados MD5 y perfil RGB completo."

### `8:20 – 9:20` | Hallazgo científico central: *Domain Shift* en Tlaxcala
- **En pantalla:** Mostrar `docs/bi_panel3_monitoreo_tlaxcala.png` (Panel BI 3), señalando el histograma de confianza conjunta con la línea punteada roja en `0.80` y la matriz $4 \times 4$.
- **Guion:**
  > "Ahora bien, el hallazgo más interesante del proyecto apareció al revisar la capa Gold con ojo crítico en lugar de aceptar las predicciones sin cuestionarlas. Como muestra el histograma del Panel BI 3, la vista oficial `v_alertas_alta_confianza` con umbral mayor o igual a 0.80 devolvió cero alertas: la confianza conjunta máxima en cambios fue 0.7424 y el promedio global fue 0.4413. Al mismo tiempo, la red etiquetó alrededor de 8 mil hectáreas de laderas volcánicas oscuras como `SeaLake` y apenas marcó `Bosque`.
  > Este resultado se explica por un *domain shift* claro en tres puntos: primero, la brecha radiométrica entre EuroSAT —Sentinel-2 Nivel-1C europeo con azul en 103.98 por dispersión atmosférica— y Tlaxcala —Nivel-2A corregido en temporada seca con azul en 46.71—; segundo, la diferencia entre bosques templados europeos en terreno plano y coníferas volcánicas con sombra de montaña en La Malinche; y tercero, el efecto de `label_smoothing=0.1`, que recorta el techo de probabilidades Softmax por debajo de 0.90 incluso en aciertos claros."

### `9:20 – 10:00` | Conclusiones y trabajo futuro
- **En pantalla:** Volver brevemente a `reporte/reporte.pdf` (Sección 7 Conclusiones) o al repositorio de GitHub `EdManu17/Big-Data-Proyecto-Final`.
- **Guion:**
  > "En conclusión, demostramos que sí es viable operar un proyecto completo de Big Data satelital y Deep Learning en la nube a costo cero, desde la lectura parcial COG hasta las vistas geoespaciales en BigQuery y la visualización explicable en Python. También comprobamos que sacar 99% de exactitud en un benchmark europeo no garantiza transferirlo en frío a otro ecosistema. Como trabajo futuro proponemos hacer ajuste fino con muestras locales en Sentinel-2 L2A, incorporar bandas infrarrojas NIR y SWIR junto con índices NDVI y NDWI para separar bien los bosques en sombra del agua, y aplicar calibración por temperatura sobre Softmax. Todo el código, el informe en LaTeX y los paneles están publicados en nuestro repositorio de GitHub. Muchas gracias por su atención."

---

## Banco de Respuestas Rápidas para Preguntas Difíciles del Profesor

### 1. ¿Por qué no montaron un clúster local de Hadoop/HDFS o Spark para cumplir con Big Data?
> "Montar un clúster local en laptops agrega mucha carga operativa (SSH, replicación manual, límites de RAM) sin darnos mejor escalabilidad real. **Google BigQuery Sandbox** nos da el mismo paradigma distribuido —almacenamiento distribuido *Colossus*, formato columnar *Capacitor* y motor paralelo *Dremel*— en modalidad *serverless* y a costo $0. Además, procesamos más de 365 millones de valores de píxel y redujimos 3.705 GB de granules Sentinel-2 a 49.46 MB vía COG y 2.79 MB en Parquet Snappy, dejando un pipeline SQL que escala sin cambios de código desde Tlaxcala hasta todo México."

### 2. ¿Por qué su vista `v_alertas_alta_confianza` ($\ge 80\%$) devolvió `0` alertas? ¿Falló el modelo?
> "No falló el entrenamiento —el modelo logró `99.01%` de exactitud en EuroSAT—; lo que evidenció es un **desplazamiento de dominio (*domain shift*)** real al aplicar en frío un clasificador entrenado en Sentinel-2 **L1C** europeo (azul medio `103.98`) sobre Sentinel-2 **L2A** de temporada seca en Tlaxcala (azul medio `46.71`), sumado a `label_smoothing=0.1` que comprime las probabilidades Softmax y a la regla estricta de confianza conjunta $\min(p_{2018}, p_{2025}) \ge 0.80$. La parte positiva es que en cambios con construcciones bien marcadas, como la celda industrial `r016_c002`, alcanzó `0.7424` de confianza conjunta y Grad-CAM confirmó visualmente las nuevas naves industriales."

### 3. ¿Cómo detectaron y corrigieron el problema del baseline `PB 05.11` en Sentinel-2?
> "En la auditoría de la capa Bronze (`03_organizar_bronze.py`) comparamos los metadatos STAC y las medias digitales brutas de ambas fechas: 2018 (`PB 02.12`) tenía medias entre `553` y `1021 DN`, mientras 2025 (`PB 05.11`) saltaba a `1606`–`2006 DN` por el desplazamiento oficial de `+1000 DN` introducido por la ESA desde `PB 04.00`. En `02_teselar_tlaxcala_parquet.py` leímos automáticamente `s2:processing_baseline` y restamos `-1000 DN` antes de escalar a `uint8`, verificando después en BigQuery que las distribuciones quedaron alineadas (`R: 86.30 vs 84.93`, `G: 67.57 vs 71.40`, `B: 46.71 vs 51.15`)."

### 4. ¿Por qué eligieron `EfficientNet-B0` sobre `ResNet50` si la diferencia en Accuracy fue solo `0.07%`?
> "Justamente porque la prueba pareada de **McNemar** ($\chi^2 = 0.0851$, $p = 0.7705 \ge 0.05$) mostró que esa diferencia de `0.07%` no es estadísticamente significativa: ambos modelos predicen igual de bien. Ante un empate estadístico, en ingeniería elegimos la arquitectura más eficiente: `EfficientNet-B0` tiene **5.9× menos parámetros** (`4.02M` vs. `23.53M`), pesa **5.8× menos** (`15.62 MB` vs. `90.06 MB`), entrenó **30.6% más rápido** y redujo la latencia de inferencia **1.4×** (`0.597` vs. `0.833 ms/img`)."
