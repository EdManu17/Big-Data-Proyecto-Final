"""
Etapa 2 (Capa Silver) — Script 02: Calibración radiométrica y teselado de Tlaxcala.

Lee los GeoTIFF Sentinel-2 L2A (B04, B03, B02, SCL) de 2018 y 2025 junto con
`metadata_escenas.json` y ejecuta:
  1. Calibración radiométrica estricta aplicando el desplazamiento registrado
     en `metadata_escenas.json` (-1000 DN en 2025 por PB 05.11 con piso en 0;
     0 DN en 2018 por PB 02.12) y normalización idéntica a RGB uint8
     (`np.clip(band / 3000.0, 0.0, 1.0) * 255`).
  2. Remuestreo de la banda SCL (20 m -> 10 m, vecino más cercano) a la malla
     exacta 2535 x 2337 de las bandas RGB para calcular `valid_pixel_pct`
     excluyendo clases SCL inválidas/nubes (`0, 1, 3, 8, 9, 10`).
  3. Teselado no traslapado de 64 x 64 píxeles (`tile_id = r{row:03d}_c{col:03d}`,
     `area_hectares = 40.96`), conservando exclusivamente las celdas con
     `valid_pixel_pct >= 95.0` en AMBOS años (emparejamiento estricto 1 a 1).
  4. Guardado de parches PNG sin pérdida en `silver/tiles_tlaxcala/{year}/{tile_id}.png`
     y exportación de los mosaicos RGB calibrados web (~1200 px de ancho) en
     `05_app_streamlit/assets/tlaxcala_{year}_rgb.png`.
  5. Cálculo de centroides WGS84 (`EPSG:32614` -> `EPSG:4326`), estadísticas RGB
     y persistencia en `silver/parquet/tlaxcala_tiles.parquet` (Snappy).
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
import yaml
from PIL import Image
from pyproj import Transformer
from rasterio.warp import Resampling, reproject
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# Clases SCL inválidas / nubes / sombras de nube / cirros (ESA Sentinel-2 L2A)
INVALID_SCL_CLASSES = np.array([0, 1, 3, 8, 9, 10], dtype=np.uint8)
REFLECTANCE_CLIP_DN = 3000.0
WEB_MOSAIC_WIDTH_PX = 1200

TLAXCALA_PARQUET_SCHEMA = pa.schema(
    [
        ("tile_uid", pa.string()),
        ("tile_id", pa.string()),
        ("row_idx", pa.int64()),
        ("col_idx", pa.int64()),
        ("capture_year", pa.int64()),
        ("capture_date", pa.date32()),
        ("centroid_lat", pa.float64()),
        ("centroid_lon", pa.float64()),
        ("area_hectares", pa.float64()),
        ("valid_pixel_pct", pa.float64()),
        ("mean_r", pa.float64()),
        ("mean_g", pa.float64()),
        ("mean_b", pa.float64()),
        ("storage_path", pa.string()),
    ]
)


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Carga la configuración global desde config.yaml."""
    if not config_path.exists():
        raise FileNotFoundError(f"No se encontró config.yaml en: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_scenes_metadata(metadata_path: Path) -> dict:
    """Carga metadata_escenas.json generado en la Etapa 1."""
    if not metadata_path.exists():
        raise FileNotFoundError(f"No se encontró metadata_escenas.json en: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_and_calibrate_year(year_meta: dict) -> dict:
    """
    Lee B04, B03, B02 y SCL para un año, aplica corrección radiométrica PB 04.00+
    según `metadata_escenas.json`, normaliza a RGB uint8 y remuestrea SCL a 10 m.
    """
    year = int(year_meta["year"])
    offset_dn = float(year_meta.get("radiometric_offset_dn", 0))
    baseline = str(year_meta.get("s2_processing_baseline", "unknown"))
    capture_date = datetime.date.fromisoformat(year_meta["capture_date"])

    band_paths = {
        b: PROJECT_ROOT / year_meta["bands"][b]["path"]
        for b in ("B04", "B03", "B02", "SCL")
    }
    for b, p in band_paths.items():
        if not p.exists():
            raise FileNotFoundError(f"No se encontró la banda {b} ({year}): {p}")

    # Leer banda de referencia B04 (Rojo, 10 m)
    with rasterio.open(band_paths["B04"]) as src_r:
        ref_crs = src_r.crs
        ref_transform = src_r.transform
        ref_height = src_r.height
        ref_width = src_r.width
        raw_r = src_r.read(1)

    with rasterio.open(band_paths["B03"]) as src_g:
        if (src_g.height, src_g.width) != (ref_height, ref_width) or src_g.transform != ref_transform:
            raise ValueError(f"B03 ({year}) no está alineada con B04.")
        raw_g = src_g.read(1)

    with rasterio.open(band_paths["B02"]) as src_b:
        if (src_b.height, src_b.width) != (ref_height, ref_width) or src_b.transform != ref_transform:
            raise ValueError(f"B02 ({year}) no está alineada con B04.")
        raw_b = src_b.read(1)

    # Calibración radiométrica estricta:
    # 1) Aplicar offset registrado (-1000 DN en 2025, 0 DN en 2018) con piso en 0.
    # 2) Normalización idéntica a uint8: np.clip(band / 3000.0, 0.0, 1.0) * 255
    raw_means_dn = {
        "R": float(raw_r.mean()),
        "G": float(raw_g.mean()),
        "B": float(raw_b.mean()),
    }

    corr_r = np.maximum(raw_r.astype(np.float32) + offset_dn, 0.0)
    corr_g = np.maximum(raw_g.astype(np.float32) + offset_dn, 0.0)
    corr_b = np.maximum(raw_b.astype(np.float32) + offset_dn, 0.0)

    cal_means_dn = {
        "R": float(corr_r.mean()),
        "G": float(corr_g.mean()),
        "B": float(corr_b.mean()),
    }

    r_u8 = np.rint(np.clip(corr_r / REFLECTANCE_CLIP_DN, 0.0, 1.0) * 255.0).astype(np.uint8)
    g_u8 = np.rint(np.clip(corr_g / REFLECTANCE_CLIP_DN, 0.0, 1.0) * 255.0).astype(np.uint8)
    b_u8 = np.rint(np.clip(corr_b / REFLECTANCE_CLIP_DN, 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb_u8 = np.stack([r_u8, g_u8, b_u8], axis=-1)

    cal_means_u8 = {
        "R": float(r_u8.mean()),
        "G": float(g_u8.mean()),
        "B": float(b_u8.mean()),
    }

    # Remuestrear SCL (20 m -> 10 m, vecino más cercano) a la malla exacta de B04
    scl_10m = np.zeros((ref_height, ref_width), dtype=np.uint8)
    with rasterio.open(band_paths["SCL"]) as src_scl:
        reproject(
            source=rasterio.band(src_scl, 1),
            destination=scl_10m,
            src_transform=src_scl.transform,
            src_crs=src_scl.crs,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )

    valid_mask = ~np.isin(scl_10m, INVALID_SCL_CLASSES)

    return {
        "year": year,
        "capture_date": capture_date,
        "baseline": baseline,
        "offset_dn": offset_dn,
        "crs": ref_crs,
        "transform": ref_transform,
        "height": ref_height,
        "width": ref_width,
        "rgb_u8": rgb_u8,
        "valid_mask": valid_mask,
        "raw_means_dn": raw_means_dn,
        "cal_means_dn": cal_means_dn,
        "cal_means_u8": cal_means_u8,
    }


def export_web_mosaic(rgb_u8: np.ndarray, out_path: Path, target_width: int = WEB_MOSAIC_WIDTH_PX) -> Tuple[int, int]:
    """Exporta el mosaico RGB calibrado en resolución optimizada para web (~1200 px de ancho)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(rgb_u8, mode="RGB")
    orig_w, orig_h = img.size
    target_h = int(round(orig_h * (target_width / orig_w)))
    resized = img.resize((target_width, target_h), resample=Image.Resampling.LANCZOS)
    resized.save(out_path, format="PNG", optimize=True)
    return target_width, target_h


def tile_and_pair_years(
    data_2018: dict,
    data_2025: dict,
    cfg: dict,
) -> Tuple[pd.DataFrame, dict]:
    """
    Tesela ambos años en cuadrícula exacta 64 x 64 sin traslape, conserva únicamente
    las celdas con valid_pixel_pct >= 95.0 en AMBOS años y guarda los parches PNG.
    """
    if (
        data_2018["height"] != data_2025["height"]
        or data_2018["width"] != data_2025["width"]
        or data_2018["transform"] != data_2025["transform"]
        or data_2018["crs"] != data_2025["crs"]
    ):
        raise ValueError("Las mallas espaciales de 2018 y 2025 no coinciden exactamente.")

    tile_size = int(cfg["geospatial"]["tile_size_px"])
    tile_area_ha = float(cfg["geospatial"]["tile_area_hectares"])
    min_valid_pct = 100.0 - float(cfg["geospatial"]["max_invalid_pixel_pct"])

    height = data_2018["height"]
    width = data_2018["width"]
    transform = data_2018["transform"]
    target_crs = cfg["geospatial"]["target_crs"]
    source_crs = cfg["geospatial"]["source_crs"]

    n_rows = height // tile_size
    n_cols = width // tile_size
    total_grid_cells = n_rows * n_cols

    transformer = Transformer.from_crs(target_crs, source_crs, always_xy=True)

    tiles_root = PROJECT_ROOT / cfg["paths"]["silver"]["tiles_dir"]
    dir_2018 = tiles_root / "2018"
    dir_2025 = tiles_root / "2025"
    dir_2018.mkdir(parents=True, exist_ok=True)
    dir_2025.mkdir(parents=True, exist_ok=True)

    # Limpiar PNGs previos para evitar residuos de ejecuciones anteriores
    for d in (dir_2018, dir_2025):
        for old_png in d.glob("*.png"):
            old_png.unlink()

    records: List[dict] = []
    discarded_2018 = 0
    discarded_2025 = 0
    discarded_both = 0
    kept_pairs = 0

    print(
        f"[INFO] Teselando malla {width}x{height} px en cuadrícula {n_rows}x{n_cols} "
        f"({total_grid_cells:,} celdas de {tile_size}x{tile_size} px, umbral >= {min_valid_pct:.1f}%)..."
    )

    pbar = tqdm(total=total_grid_cells, desc="Teselando Tlaxcala", unit="celda", ascii=True)
    for r in range(n_rows):
        y0 = r * tile_size
        y1 = y0 + tile_size
        for c in range(n_cols):
            x0 = c * tile_size
            x1 = x0 + tile_size

            valid_18 = float(data_2018["valid_mask"][y0:y1, x0:x1].mean() * 100.0)
            valid_25 = float(data_2025["valid_mask"][y0:y1, x0:x1].mean() * 100.0)

            ok_18 = valid_18 >= min_valid_pct
            ok_25 = valid_25 >= min_valid_pct

            if not (ok_18 and ok_25):
                if not ok_18 and not ok_25:
                    discarded_both += 1
                elif not ok_18:
                    discarded_2018 += 1
                else:
                    discarded_2025 += 1
                pbar.update(1)
                continue

            tile_id = f"r{r:03d}_c{c:03d}"

            # Centroide geográfico en EPSG:32614 -> EPSG:4326
            center_col = x0 + tile_size / 2.0
            center_row = y0 + tile_size / 2.0
            utm_x, utm_y = transform * (center_col, center_row)
            centroid_lon, centroid_lat = transformer.transform(utm_x, utm_y)

            for year_data, valid_pct, out_dir in (
                (data_2018, valid_18, dir_2018),
                (data_2025, valid_25, dir_2025),
            ):
                year = year_data["year"]
                patch = year_data["rgb_u8"][y0:y1, x0:x1, :]
                png_path = out_dir / f"{tile_id}.png"
                Image.fromarray(patch, mode="RGB").save(png_path, format="PNG")

                patch_f = patch.astype(np.float64)
                ch_means = patch_f.mean(axis=(0, 1))

                records.append(
                    {
                        "tile_uid": f"{year}_{tile_id}",
                        "tile_id": tile_id,
                        "row_idx": r,
                        "col_idx": c,
                        "capture_year": year,
                        "capture_date": year_data["capture_date"],
                        "centroid_lat": float(centroid_lat),
                        "centroid_lon": float(centroid_lon),
                        "area_hectares": tile_area_ha,
                        "valid_pixel_pct": round(valid_pct, 4),
                        "mean_r": float(ch_means[0]),
                        "mean_g": float(ch_means[1]),
                        "mean_b": float(ch_means[2]),
                        "storage_path": f"silver/tiles_tlaxcala/{year}/{tile_id}.png",
                    }
                )

            kept_pairs += 1
            pbar.update(1)
    pbar.close()

    df = pd.DataFrame.from_records(records)
    df = df.sort_values(["capture_year", "row_idx", "col_idx"]).reset_index(drop=True)

    # Validación estricta 1 a 1
    ids_18 = set(df.loc[df["capture_year"] == 2018, "tile_id"])
    ids_25 = set(df.loc[df["capture_year"] == 2025, "tile_id"])
    if ids_18 != ids_25 or len(ids_18) != kept_pairs:
        raise AssertionError("Falló la verificación de emparejamiento 1 a 1 entre 2018 y 2025.")

    stats = {
        "grid_rows": n_rows,
        "grid_cols": n_cols,
        "total_grid_cells": total_grid_cells,
        "kept_paired_cells": kept_pairs,
        "total_bitemporal_rows": len(df),
        "discarded_only_2018": discarded_2018,
        "discarded_only_2025": discarded_2025,
        "discarded_both": discarded_both,
        "monitored_hectares": round(kept_pairs * tile_area_ha, 2),
    }
    return df, stats


def save_parquet(df: pd.DataFrame, out_path: Path) -> None:
    """Guarda `tlaxcala_tiles.parquet` con compresión Snappy y esquema explícito."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_cols = [field.name for field in TLAXCALA_PARQUET_SCHEMA]
    table = pa.Table.from_pandas(
        df[ordered_cols], schema=TLAXCALA_PARQUET_SCHEMA, preserve_index=False
    )
    pq.write_table(table, out_path, compression="snappy")


def print_report(
    data_2018: dict,
    data_2025: dict,
    df: pd.DataFrame,
    stats: dict,
    parquet_path: Path,
    mosaic_18_path: Path,
    mosaic_25_path: Path,
) -> None:
    """Imprime reporte de calibración radiométrica y teselado Silver."""
    pq_kb = parquet_path.stat().st_size / 1024.0
    m18_mb = mosaic_18_path.stat().st_size / (1024 * 1024)
    m25_mb = mosaic_25_path.stat().st_size / (1024 * 1024)

    t18 = df[df["capture_year"] == 2018]
    t25 = df[df["capture_year"] == 2025]

    print("\n" + "=" * 78)
    print("RESUMEN CAPA SILVER — CALIBRACIÓN RADIOMÉTRICA Y TESELADO TLAXCALA")
    print("=" * 78)
    print("1. Consistencia Radiométrica (Mosaico completo 2535 x 2337):")
    print(
        f"   2018 (PB {data_2018['baseline']}, offset {data_2018['offset_dn']:+.0f} DN) | "
        f"DN crudo R/G/B: {data_2018['raw_means_dn']['R']:.1f} / "
        f"{data_2018['raw_means_dn']['G']:.1f} / {data_2018['raw_means_dn']['B']:.1f} -> "
        f"uint8: {data_2018['cal_means_u8']['R']:.2f} / "
        f"{data_2018['cal_means_u8']['G']:.2f} / {data_2018['cal_means_u8']['B']:.2f}"
    )
    print(
        f"   2025 (PB {data_2025['baseline']}, offset {data_2025['offset_dn']:+.0f} DN) | "
        f"DN crudo R/G/B: {data_2025['raw_means_dn']['R']:.1f} / "
        f"{data_2025['raw_means_dn']['G']:.1f} / {data_2025['raw_means_dn']['B']:.1f} -> "
        f"DN corr: {data_2025['cal_means_dn']['R']:.1f} / "
        f"{data_2025['cal_means_dn']['G']:.1f} / {data_2025['cal_means_dn']['B']:.1f} -> "
        f"uint8: {data_2025['cal_means_u8']['R']:.2f} / "
        f"{data_2025['cal_means_u8']['G']:.2f} / {data_2025['cal_means_u8']['B']:.2f}"
    )
    print("-" * 78)
    print("2. Teselado 64 x 64 px y emparejamiento 1:1 (valid_pixel_pct >= 95.0%):")
    print(
        f"   Cuadrícula completa : {stats['grid_rows']} filas x {stats['grid_cols']} cols = "
        f"{stats['total_grid_cells']:,} celdas"
    )
    print(
        f"   Celdas descartadas  : solo_2018={stats['discarded_only_2018']}, "
        f"solo_2025={stats['discarded_only_2025']}, ambos={stats['discarded_both']}"
    )
    print(f"   Pares válidos (1:1) : {stats['kept_paired_cells']:,} celdas por año")
    print(f"   Filas totales tabla : {stats['total_bitemporal_rows']:,} (2018 + 2025)")
    print(f"   Superficie total    : {stats['monitored_hectares']:,.2f} hectáreas")
    print(
        f"   Medias RGB parches  : 2018 = ({t18['mean_r'].mean():.2f}, {t18['mean_g'].mean():.2f}, {t18['mean_b'].mean():.2f}) | "
        f"2025 = ({t25['mean_r'].mean():.2f}, {t25['mean_g'].mean():.2f}, {t25['mean_b'].mean():.2f})"
    )
    print("-" * 78)
    print("3. Artefactos generados:")
    print(f"   Parquet Silver      : {parquet_path} ({pq_kb:.2f} KB, Snappy)")
    print(f"   Mosaico web 2018    : {mosaic_18_path} ({m18_mb:.2f} MB)")
    print(f"   Mosaico web 2025    : {mosaic_25_path} ({m25_mb:.2f} MB)")
    print("=" * 78 + "\n")


def main() -> int:
    cfg = load_config()
    metadata_path = PROJECT_ROOT / cfg["paths"]["bronze"]["sentinel2_metadata"]
    scenes_meta = load_scenes_metadata(metadata_path)

    print("[INFO] Cargando y calibrando escenas Sentinel-2 L2A (2018 y 2025)...")
    data_2018 = load_and_calibrate_year(scenes_meta["years"]["2018"])
    data_2025 = load_and_calibrate_year(scenes_meta["years"]["2025"])

    # Exportar mosaicos RGB web (~1200 px de ancho)
    assets_dir = PROJECT_ROOT / "05_app_streamlit" / "assets"
    mosaic_18_path = assets_dir / "tlaxcala_2018_rgb.png"
    mosaic_25_path = assets_dir / "tlaxcala_2025_rgb.png"
    w18, h18 = export_web_mosaic(data_2018["rgb_u8"], mosaic_18_path)
    w25, h25 = export_web_mosaic(data_2025["rgb_u8"], mosaic_25_path)
    print(f"[OK] Mosaicos web exportados: 2018 ({w18}x{h18}), 2025 ({w25}x{h25})")

    # Teselar y emparejar 1 a 1
    df, stats = tile_and_pair_years(data_2018, data_2025, cfg)

    parquet_dir = PROJECT_ROOT / cfg["paths"]["silver"]["parquet_dir"]
    parquet_path = parquet_dir / "tlaxcala_tiles.parquet"
    save_parquet(df, parquet_path)

    print_report(
        data_2018,
        data_2025,
        df,
        stats,
        parquet_path,
        mosaic_18_path,
        mosaic_25_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
