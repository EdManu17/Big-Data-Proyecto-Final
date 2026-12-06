-- ==============================================================================
-- Etapa 2 (Capa Silver / BigQuery Sandbox) — Consultas SQL de EDA y Auditoría
-- Proyecto: bigdata-tlaxcala-lulc | Dataset: landcover_tlaxcala
-- ==============================================================================

-- ------------------------------------------------------------------------------
-- 1. Vista analítica obligatoria: landcover_tlaxcala.v_eda_clases
--    Conteo por clase, distribución train/val/test, medias/desviaciones RGB
--    y conteo de hashes MD5 únicos para auditoría de duplicados.
-- ------------------------------------------------------------------------------
CREATE OR REPLACE VIEW `bigdata-tlaxcala-lulc.landcover_tlaxcala.v_eda_clases` AS
WITH totales AS (
  SELECT COUNT(*) AS total_global
  FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.eurosat_metadata`
)
SELECT
  e.label_id,
  e.label,
  COUNT(*) AS total_imagenes,
  ROUND(100.0 * COUNT(*) / ANY_VALUE(t.total_global), 2) AS pct_dataset,
  COUNTIF(e.split = 'train') AS n_train,
  COUNTIF(e.split = 'val') AS n_val,
  COUNTIF(e.split = 'test') AS n_test,
  COUNTIF(e.is_valid) AS n_validas,
  COUNT(DISTINCT e.md5_hash) AS hashes_md5_unicos,
  COUNT(*) - COUNT(DISTINCT e.md5_hash) AS duplicados_md5_en_clase,
  ROUND(AVG(e.mean_r), 3) AS mean_r,
  ROUND(AVG(e.mean_g), 3) AS mean_g,
  ROUND(AVG(e.mean_b), 3) AS mean_b,
  ROUND(AVG(e.std_r), 3) AS avg_std_r,
  ROUND(AVG(e.std_g), 3) AS avg_std_g,
  ROUND(AVG(e.std_b), 3) AS avg_std_b,
  ROUND(AVG(e.brightness_mean), 3) AS brightness_mean,
  ROUND(AVG(e.file_size_bytes), 1) AS avg_file_size_bytes
FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.eurosat_metadata` AS e
CROSS JOIN totales AS t
GROUP BY e.label_id, e.label;

-- ------------------------------------------------------------------------------
-- 2. Auditoría de integridad global en eurosat_metadata
--    (total, válidos, nulos en campos críticos, duplicados por md5_hash y splits)
-- ------------------------------------------------------------------------------
SELECT
  COUNT(*) AS total_filas,
  COUNTIF(is_valid) AS total_validas,
  COUNTIF(NOT is_valid) AS total_invalidas,
  COUNTIF(
    image_id IS NULL OR label IS NULL OR label_id IS NULL OR split IS NULL
    OR storage_path IS NULL OR md5_hash IS NULL OR mean_r IS NULL
    OR mean_g IS NULL OR mean_b IS NULL OR brightness_mean IS NULL
  ) AS filas_con_nulos,
  COUNTIF(width != 64 OR height != 64 OR channels != 3) AS dimensiones_anomalas,
  COUNT(DISTINCT image_id) AS image_ids_unicos,
  COUNT(DISTINCT md5_hash) AS hashes_md5_unicos,
  COUNT(*) - COUNT(DISTINCT md5_hash) AS filas_duplicadas_md5,
  COUNTIF(split = 'train') AS n_train,
  COUNTIF(split = 'val') AS n_val,
  COUNTIF(split = 'test') AS n_test,
  ROUND(AVG(mean_r), 3) AS global_mean_r,
  ROUND(AVG(mean_g), 3) AS global_mean_g,
  ROUND(AVG(mean_b), 3) AS global_mean_b,
  ROUND(AVG(brightness_mean), 3) AS global_brightness_mean
FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.eurosat_metadata`;

-- ------------------------------------------------------------------------------
-- 3. Resumen de duplicados por md5_hash en eurosat_metadata (misma clase vs. entre clases)
-- ------------------------------------------------------------------------------
WITH dup_hashes AS (
  SELECT
    md5_hash,
    COUNT(*) AS repeticiones,
    COUNT(DISTINCT label) AS clases_distintas
  FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.eurosat_metadata`
  GROUP BY md5_hash
  HAVING COUNT(*) > 1
)
SELECT
  COUNT(*) AS grupos_md5_duplicados,
  COALESCE(SUM(repeticiones - 1), 0) AS imagenes_excedentes_md5,
  COUNTIF(clases_distintas = 1) AS grupos_misma_clase,
  COUNTIF(clases_distintas > 1) AS grupos_entre_clases
FROM dup_hashes;

-- ------------------------------------------------------------------------------
-- 4. Consulta sobre la vista v_eda_clases ordenada por label_id
-- ------------------------------------------------------------------------------
SELECT *
FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.v_eda_clases`
ORDER BY label_id;

-- ------------------------------------------------------------------------------
-- 5. Auditoría por año en tlaxcala_tiles (celdas, hectáreas y calibración RGB 2018 vs. 2025)
-- ------------------------------------------------------------------------------
SELECT
  capture_year,
  MIN(capture_date) AS fecha_captura,
  COUNT(*) AS total_celdas,
  COUNT(DISTINCT tile_id) AS tile_ids_unicos,
  ROUND(SUM(area_hectares), 2) AS hectareas_totales,
  ROUND(MIN(valid_pixel_pct), 2) AS min_valid_pixel_pct,
  ROUND(AVG(valid_pixel_pct), 3) AS avg_valid_pixel_pct,
  ROUND(AVG(mean_r), 3) AS mean_r,
  ROUND(AVG(mean_g), 3) AS mean_g,
  ROUND(AVG(mean_b), 3) AS mean_b,
  ROUND(STDDEV(mean_r), 3) AS std_mean_r,
  ROUND(STDDEV(mean_g), 3) AS std_mean_g,
  ROUND(STDDEV(mean_b), 3) AS std_mean_b
FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.tlaxcala_tiles`
GROUP BY capture_year
ORDER BY capture_year;

-- ------------------------------------------------------------------------------
-- 6. Verificación de emparejamiento estricto 1:1 entre 2018 y 2025 en tlaxcala_tiles
-- ------------------------------------------------------------------------------
WITH t18 AS (
  SELECT tile_id, area_hectares, mean_r, mean_g, mean_b
  FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.tlaxcala_tiles`
  WHERE capture_year = 2018
),
t25 AS (
  SELECT tile_id, area_hectares, mean_r, mean_g, mean_b
  FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.tlaxcala_tiles`
  WHERE capture_year = 2025
)
SELECT
  COUNTIF(t18.tile_id IS NOT NULL AND t25.tile_id IS NOT NULL) AS celdas_emparejadas_1a1,
  COUNTIF(t18.tile_id IS NOT NULL AND t25.tile_id IS NULL) AS solo_2018,
  COUNTIF(t18.tile_id IS NULL AND t25.tile_id IS NOT NULL) AS solo_2025,
  ROUND(SUM(IF(t18.tile_id IS NOT NULL AND t25.tile_id IS NOT NULL, t18.area_hectares, 0)), 2) AS hectareas_monitoreadas,
  ROUND(AVG(t25.mean_r - t18.mean_r), 3) AS delta_mean_r_2025_vs_2018,
  ROUND(AVG(t25.mean_g - t18.mean_g), 3) AS delta_mean_g_2025_vs_2018,
  ROUND(AVG(t25.mean_b - t18.mean_b), 3) AS delta_mean_b_2025_vs_2018
FROM t18
FULL OUTER JOIN t25 USING (tile_id);

-- ------------------------------------------------------------------------------
-- 7. Extensión geográfica real en WGS84 usando columna nativa GEOGRAPHY (geom)
-- ------------------------------------------------------------------------------
WITH bbox AS (
  SELECT
    ST_BOUNDINGBOX(ST_UNION_AGG(geom)) AS bb,
    COUNT(DISTINCT tile_id) AS celdas_geograficas_unicas,
    COUNTIF(geom IS NULL) AS geoms_nulos,
    MIN(centroid_lat) AS min_lat,
    MAX(centroid_lat) AS max_lat,
    MIN(centroid_lon) AS min_lon,
    MAX(centroid_lon) AS max_lon
  FROM `bigdata-tlaxcala-lulc.landcover_tlaxcala.tlaxcala_tiles`
  WHERE capture_year = 2018
)
SELECT
  celdas_geograficas_unicas,
  geoms_nulos,
  ROUND(bb.xmin, 6) AS bbox_min_lon,
  ROUND(bb.xmax, 6) AS bbox_max_lon,
  ROUND(bb.ymin, 6) AS bbox_min_lat,
  ROUND(bb.ymax, 6) AS bbox_max_lat,
  ROUND(
    ST_DISTANCE(
      ST_GEOGPOINT(bb.xmin, (bb.ymin + bb.ymax) / 2.0),
      ST_GEOGPOINT(bb.xmax, (bb.ymin + bb.ymax) / 2.0)
    ) / 1000.0,
    2
  ) AS ancho_este_oeste_km,
  ROUND(
    ST_DISTANCE(
      ST_GEOGPOINT((bb.xmin + bb.xmax) / 2.0, bb.ymin),
      ST_GEOGPOINT((bb.xmin + bb.xmax) / 2.0, bb.ymax)
    ) / 1000.0,
    2
  ) AS alto_norte_sur_km
FROM bbox;
