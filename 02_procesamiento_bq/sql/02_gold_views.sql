-- ==============================================================================
-- Etapa 4 (Capa Gold / BigQuery Sandbox) — Vistas Analíticas de Evaluación y
-- Detección Bitemporal de Cambios Territoriales (2018 vs. 2025)
-- Proyecto: bigdata-tlaxcala-lulc | Dataset: landcover_tlaxcala
-- 100% compatible con BigQuery Sandbox (solo DDL idempotente, cero DML).
-- ==============================================================================

-- ------------------------------------------------------------------------------
-- 1. Vista Gold: v_matriz_confusion
--    Conteo agrupado por (model_name, true_label, pred_label) y porcentaje
--    normalizado por fila (clase real) para ambos modelos CNN.
-- ------------------------------------------------------------------------------
CREATE OR REPLACE VIEW `bigdata-tlaxcala-lulc.landcover_tlaxcala.v_matriz_confusion` AS
WITH conteos AS (
  SELECT
    model_name,
    true_label,
    pred_label,
    COUNT(*) AS conteo
  FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.eurosat_test_predictions`
  GROUP BY model_name, true_label, pred_label
)
SELECT
  model_name,
  true_label,
  pred_label,
  conteo,
  SUM(conteo) OVER (PARTITION BY model_name, true_label) AS total_clase_real,
  ROUND(
    100.0 * conteo / SUM(conteo) OVER (PARTITION BY model_name, true_label),
    2
  ) AS pct_fila,
  ROUND(
    conteo / SUM(conteo) OVER (PARTITION BY model_name, true_label),
    4
  ) AS proporcion_fila
FROM conteos;

-- ------------------------------------------------------------------------------
-- 2. Vista Gold: v_deteccion_cambios
--    INNER JOIN 1:1 entre bitemporal_predictions de 2018 (T1) y 2025 (T2) por
--    tile_id unido a tlaxcala_tiles (centroid_lat, centroid_lon, geom,
--    area_hectares). Reporta nivel fino (10 clases EuroSAT) y nivel robusto
--    (4 macro-categorías ecológicas para mitigar Domain Shift).
-- ------------------------------------------------------------------------------
CREATE OR REPLACE VIEW `bigdata-tlaxcala-lulc.landcover_tlaxcala.v_deteccion_cambios` AS
WITH p2018 AS (
  SELECT
    tile_id,
    model_name,
    pred_label AS clase_2018,
    confidence AS conf_2018,
    top2_label AS top2_2018,
    top2_conf AS top2_conf_2018,
    top3_label AS top3_2018,
    top3_conf AS top3_conf_2018,
    gradcam_asset_path AS gradcam_asset_2018,
    CASE
      WHEN pred_label = 'Forest' THEN 'Bosque'
      WHEN pred_label IN ('Residential', 'Industrial', 'Highway') THEN 'Urbano_Infraestructura'
      WHEN pred_label IN ('AnnualCrop', 'PermanentCrop', 'Pasture', 'HerbaceousVegetation') THEN 'Agricola_Vegetacion_Abierta'
      WHEN pred_label IN ('River', 'SeaLake') THEN 'Cuerpos_Agua'
      ELSE 'Otro'
    END AS macro_clase_2018
  FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.bitemporal_predictions`
  WHERE capture_year = 2018
),
p2025 AS (
  SELECT
    tile_id,
    model_name,
    pred_label AS clase_2025,
    confidence AS conf_2025,
    top2_label AS top2_2025,
    top2_conf AS top2_conf_2025,
    top3_label AS top3_2025,
    top3_conf AS top3_conf_2025,
    gradcam_asset_path AS gradcam_asset_2025,
    CASE
      WHEN pred_label = 'Forest' THEN 'Bosque'
      WHEN pred_label IN ('Residential', 'Industrial', 'Highway') THEN 'Urbano_Infraestructura'
      WHEN pred_label IN ('AnnualCrop', 'PermanentCrop', 'Pasture', 'HerbaceousVegetation') THEN 'Agricola_Vegetacion_Abierta'
      WHEN pred_label IN ('River', 'SeaLake') THEN 'Cuerpos_Agua'
      ELSE 'Otro'
    END AS macro_clase_2025
  FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.bitemporal_predictions`
  WHERE capture_year = 2025
),
geo AS (
  SELECT
    tile_id,
    row_idx,
    col_idx,
    centroid_lat,
    centroid_lon,
    geom,
    area_hectares
  FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.tlaxcala_tiles`
  WHERE capture_year = 2018
)
SELECT
  p18.tile_id,
  g.row_idx,
  g.col_idx,
  p18.model_name,
  g.centroid_lat,
  g.centroid_lon,
  g.geom,
  g.area_hectares,
  -- Nivel fino (10 clases EuroSAT)
  p18.clase_2018,
  p18.conf_2018,
  p25.clase_2025,
  p25.conf_2025,
  (p18.clase_2018 != p25.clase_2025) AS cambio_detectado,
  LEAST(p18.conf_2018, p25.conf_2025) AS confianza_conjunta,
  p18.top2_2018,
  p18.top2_conf_2018,
  p18.top3_2018,
  p18.top3_conf_2018,
  p25.top2_2025,
  p25.top2_conf_2025,
  p25.top3_2025,
  p25.top3_conf_2025,
  p18.gradcam_asset_2018,
  p25.gradcam_asset_2025,
  -- Nivel robusto (4 macro-categorías ecológicas)
  p18.macro_clase_2018,
  p25.macro_clase_2025,
  (p18.macro_clase_2018 != p25.macro_clase_2025) AS cambio_macro,
  CASE
    WHEN p18.macro_clase_2018 = 'Bosque' AND p25.macro_clase_2025 != 'Bosque'
      THEN 'Perdida_Forestal'
    WHEN p18.macro_clase_2018 != 'Urbano_Infraestructura' AND p25.macro_clase_2025 = 'Urbano_Infraestructura'
      THEN 'Expansion_Urbana_Industrial'
    WHEN p18.macro_clase_2018 != 'Bosque' AND p25.macro_clase_2025 = 'Bosque'
      THEN 'Recuperacion_Forestal'
    WHEN p18.macro_clase_2018 = p25.macro_clase_2025
      THEN 'Sin_Cambio_Macro'
    ELSE 'Otra_Transicion'
  END AS categoria_cambio
FROM p2018 AS p18
INNER JOIN p2025 AS p25
  ON p18.tile_id = p25.tile_id
INNER JOIN geo AS g
  ON p18.tile_id = g.tile_id;

-- ------------------------------------------------------------------------------
-- 3. Vista Gold: v_matriz_transicion_hectareas
--    Agregación por (clase_2018, clase_2025, macro_clase_2018, macro_clase_2025)
--    con num_celdas y hectareas_totales = COUNT(*) * 40.96.
-- ------------------------------------------------------------------------------
CREATE OR REPLACE VIEW `bigdata-tlaxcala-lulc.landcover_tlaxcala.v_matriz_transicion_hectareas` AS
SELECT
  clase_2018,
  clase_2025,
  macro_clase_2018,
  macro_clase_2025,
  ANY_VALUE(cambio_detectado) AS cambio_detectado,
  ANY_VALUE(cambio_macro) AS cambio_macro,
  ANY_VALUE(categoria_cambio) AS categoria_cambio,
  COUNT(*) AS num_celdas,
  ROUND(COUNT(*) * 40.96, 2) AS hectareas_totales,
  ROUND(AVG(confianza_conjunta), 4) AS confianza_conjunta_media
FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.v_deteccion_cambios`
GROUP BY
  clase_2018,
  clase_2025,
  macro_clase_2018,
  macro_clase_2025;

-- ------------------------------------------------------------------------------
-- 4. Vista Gold: v_alertas_alta_confianza
--    Cambios estructurales de alta confianza (cambio_macro = TRUE y
--    confianza_conjunta >= 0.80) ordenados por criticidad ambiental y
--    confianza_conjunta DESC.
-- ------------------------------------------------------------------------------
CREATE OR REPLACE VIEW `bigdata-tlaxcala-lulc.landcover_tlaxcala.v_alertas_alta_confianza` AS
SELECT
  tile_id,
  row_idx,
  col_idx,
  model_name,
  centroid_lat,
  centroid_lon,
  geom,
  area_hectares,
  clase_2018,
  conf_2018,
  clase_2025,
  conf_2025,
  confianza_conjunta,
  macro_clase_2018,
  macro_clase_2025,
  categoria_cambio,
  CASE categoria_cambio
    WHEN 'Perdida_Forestal' THEN 1
    WHEN 'Expansion_Urbana_Industrial' THEN 2
    WHEN 'Recuperacion_Forestal' THEN 3
    ELSE 4
  END AS prioridad_ambiental,
  top2_2018,
  top2_conf_2018,
  top3_2018,
  top3_conf_2018,
  top2_2025,
  top2_conf_2025,
  top3_2025,
  top3_conf_2025,
  gradcam_asset_2018,
  gradcam_asset_2025
FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.v_deteccion_cambios`
WHERE cambio_macro = TRUE
  AND confianza_conjunta >= 0.80
ORDER BY
  prioridad_ambiental ASC,
  confianza_conjunta DESC;
