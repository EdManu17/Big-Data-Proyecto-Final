"""
Etapa 1 (Capa Bronze) — Script 02: Descarga de escenas Sentinel-2 L2A sobre Tlaxcala.

Consulta la API STAC de Microsoft Planetary Computer (colección sentinel-2-l2a)
para las ventanas de temporada seca de T1 (2018) y T2 (2025) definidas en
config.yaml.

Características técnicas:
- Filtra escenas con eo:cloud_cover < max_cloud_cover (5%).
- Garantiza cobertura del 100% del polígono AOI (usando una sola escena si cubre
  el 100%, o mosaico limpio de cuadrículas MGRS de la misma fecha si el AOI
  cruza más de una cuadrícula).
- Descarga las bandas B04, B03, B02 y SCL recortadas al AOI mediante lectura
  parcial por ventana sobre Cloud-Optimized GeoTIFFs (COG) para minimizar ancho
  de banda y almacenamiento local.
- Registra metadata_escenas.json con IDs STAC, fecha exacta, nubosidad,
  s2:processing_baseline (clave para detectar offset +1000 de PB 04.00+),
  CRS original, volumen bruto estimado (sin recorte) y tamaño recortado en disco.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import planetary_computer
import pyproj
import pystac_client
import rasterio
import requests
import yaml
from rasterio.io import MemoryFile
from rasterio.merge import merge as rasterio_merge
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds
import shapely
from shapely.geometry import box, shape
from shapely.ops import unary_union


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
HEAD_TIMEOUT = 20
COVERAGE_THRESHOLD = 0.999  # 99.9% para tolerar imprecisiones de vértices STAC


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Carga la configuración global desde config.yaml."""
    if not config_path.exists():
        raise FileNotFoundError(f"No se encontró config.yaml en: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def parse_processing_baseline(pb_value: Optional[str]) -> Tuple[Optional[str], bool, int]:
    """
    Analiza s2:processing_baseline (ej. '02.06', '04.00', '05.11') y determina
    si aplica el desplazamiento radiométrico oficial (+1000 DN) de Sentinel-2 PB 04.00+.
    """
    if pb_value is None:
        return None, False, 0
    pb_str = str(pb_value).strip()
    try:
        pb_float = float(pb_str)
        requires_offset = pb_float >= 4.0
        return pb_str, requires_offset, (-1000 if requires_offset else 0)
    except ValueError:
        return pb_str, False, 0


def reproject_geom(geom, transformer):
    """Reproyecta una geometría Shapely 2.x sin usar funciones deprecadas."""
    return shapely.transform(
        geom,
        lambda coords: np.column_stack(transformer.transform(coords[:, 0], coords[:, 1])),
    )


def build_aoi_geometries(bbox_wgs84: List[float], target_crs: str):
    """Construye el polígono AOI en WGS84 y proyectado al CRS métrico destino."""
    aoi_wgs84 = box(*bbox_wgs84)
    transformer = pyproj.Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    aoi_proj = reproject_geom(aoi_wgs84, transformer)
    return aoi_wgs84, aoi_proj, transformer


def compute_item_coverage_ratio(item, aoi_proj, transformer) -> float:
    """Calcula la fracción del AOI cubierta por la geometría de un ítem STAC."""
    geom_wgs84 = shape(item.geometry)
    geom_proj = reproject_geom(geom_wgs84, transformer)
    if not geom_proj.is_valid:
        geom_proj = geom_proj.buffer(0)
    inter_area = geom_proj.intersection(aoi_proj).area
    return float(inter_area / aoi_proj.area) if aoi_proj.area > 0 else 0.0


def compute_union_coverage_ratio(items: List, aoi_proj, transformer) -> float:
    """Calcula la fracción del AOI cubierta por la unión de varios ítems STAC."""
    geoms = []
    for item in items:
        geom_proj = reproject_geom(shape(item.geometry), transformer)
        if not geom_proj.is_valid:
            geom_proj = geom_proj.buffer(0)
        geoms.append(geom_proj)
    merged = unary_union(geoms)
    inter_area = merged.intersection(aoi_proj).area
    return float(inter_area / aoi_proj.area) if aoi_proj.area > 0 else 0.0


def deduplicate_same_date_tiles(items: List) -> List:
    """
    Si en la misma fecha existen múltiples productos para la misma cuadrícula
    MGRS (ej. reprocesamiento de baseline), conserva el más reciente / menor
    porcentaje de nodata.
    """
    by_mgrs: Dict[str, List] = defaultdict(list)
    for item in items:
        mgrs = item.properties.get("s2:mgrs_tile", item.id)
        by_mgrs[mgrs].append(item)

    selected = []
    for _, tile_items in sorted(by_mgrs.items()):
        tile_items.sort(
            key=lambda it: (
                float(it.properties.get("eo:cloud_cover", 100.0)),
                float(it.properties.get("s2:nodata_pixel_percentage", 100.0)),
                -float(it.properties.get("s2:processing_baseline", 0.0) or 0.0),
            )
        )
        selected.append(tile_items[0])
    return selected


def select_candidate_groups(
    items: List,
    aoi_proj,
    transformer,
    max_cloud_cover: float,
) -> List[dict]:
    """
    Ordena candidatos que cubren el 100% del AOI con eo:cloud_cover < max_cloud_cover.
    Prioriza:
      1) Escenas únicas que cubran >= 99.9% del AOI (ordenadas por menor nubosidad).
      2) Si ninguna escena única cubre el 100%, mosaicos de la misma fecha cuya
         unión cubra >= 99.9% del AOI (ordenados por menor nubosidad máxima/media).
    """
    filtered = [
        it
        for it in items
        if float(it.properties.get("eo:cloud_cover", 100.0)) < max_cloud_cover
    ]

    single_candidates = []
    for it in filtered:
        cov = compute_item_coverage_ratio(it, aoi_proj, transformer)
        if cov >= COVERAGE_THRESHOLD:
            single_candidates.append(
                {
                    "is_mosaic": False,
                    "items": [it],
                    "coverage_ratio": cov,
                    "capture_date": it.datetime.strftime("%Y-%m-%d"),
                    "max_cloud": float(it.properties.get("eo:cloud_cover", 100.0)),
                    "mean_cloud": float(it.properties.get("eo:cloud_cover", 100.0)),
                    "nodata_pct": float(it.properties.get("s2:nodata_pixel_percentage", 0.0)),
                }
            )

    single_candidates.sort(
        key=lambda c: (c["max_cloud"], c["nodata_pct"], c["capture_date"])
    )

    # Agrupar por fecha para posibles mosaicos multi-MGRS
    by_date: Dict[str, List] = defaultdict(list)
    for it in filtered:
        date_key = it.datetime.strftime("%Y-%m-%d")
        by_date[date_key].append(it)

    mosaic_candidates = []
    for date_key, date_items in by_date.items():
        dedup = deduplicate_same_date_tiles(date_items)
        if len(dedup) < 2:
            continue
        # Mantener solo los tiles que realmente intersectan el AOI
        relevant = [
            it for it in dedup if compute_item_coverage_ratio(it, aoi_proj, transformer) > 0.001
        ]
        if len(relevant) < 2:
            continue
        cov = compute_union_coverage_ratio(relevant, aoi_proj, transformer)
        if cov >= COVERAGE_THRESHOLD:
            clouds = [float(it.properties.get("eo:cloud_cover", 100.0)) for it in relevant]
            nodatas = [float(it.properties.get("s2:nodata_pixel_percentage", 0.0)) for it in relevant]
            mosaic_candidates.append(
                {
                    "is_mosaic": True,
                    "items": relevant,
                    "coverage_ratio": cov,
                    "capture_date": date_key,
                    "max_cloud": max(clouds),
                    "mean_cloud": float(np.mean(clouds)),
                    "nodata_pct": float(np.mean(nodatas)),
                }
            )

    mosaic_candidates.sort(
        key=lambda c: (c["max_cloud"], c["mean_cloud"], c["nodata_pct"], c["capture_date"])
    )

    # Prioridad: escena única primero; mosaico como respaldo si no hay escena única
    return single_candidates + mosaic_candidates


def fetch_remote_file_size_bytes(url: str) -> Optional[int]:
    """Obtiene el tamaño real en bytes de un asset COG mediante petición HTTP HEAD."""
    try:
        resp = requests.head(url, timeout=HEAD_TIMEOUT, allow_redirects=True)
        if resp.status_code == 200 and "Content-Length" in resp.headers:
            return int(resp.headers["Content-Length"])
    except requests.RequestException:
        return None
    return None


def estimate_full_scenes_volume(signed_items: List, requested_bands: List[str]) -> dict:
    """
    Estima el volumen bruto sin recorte de las escenas completas consultadas:
      - Peso exacto (vía HTTP HEAD) de las 4 bandas solicitadas (B04, B03, B02, SCL)
        en su extensión completa de 100x100 km.
      - Peso total de todos los assets ráster GeoTIFF (.tif) de las escenas completas
        (volumen bruto del granule Sentinel-2 L2A).
    """
    four_bands_bytes = 0
    all_raster_assets_bytes = 0
    head_hits_4bands = 0
    head_hits_all = 0
    per_scene_details = []

    for item in signed_items:
        scene_4b_bytes = 0
        scene_all_bytes = 0
        for asset_key, asset in item.assets.items():
            href = asset.href
            media_type = (asset.media_type or "").lower()
            is_tiff = "tiff" in media_type or href.lower().split("?")[0].endswith((".tif", ".tiff"))

            if asset_key in requested_bands:
                size = asset.extra_fields.get("file:size")
                if size is None:
                    size = fetch_remote_file_size_bytes(href)
                if size is not None:
                    size = int(size)
                    scene_4b_bytes += size
                    scene_all_bytes += size
                    head_hits_4bands += 1
                    head_hits_all += 1
                else:
                    # Respaldo teórico sin compresión (10980x10980 uint16 ó 5490x5490 uint8)
                    fallback = (5490 * 5490) if asset_key == "SCL" else (10980 * 10980 * 2)
                    scene_4b_bytes += fallback
                    scene_all_bytes += fallback
            elif is_tiff:
                size = asset.extra_fields.get("file:size")
                if size is None:
                    size = fetch_remote_file_size_bytes(href)
                if size is not None:
                    scene_all_bytes += int(size)
                    head_hits_all += 1

        four_bands_bytes += scene_4b_bytes
        all_raster_assets_bytes += scene_all_bytes
        per_scene_details.append(
            {
                "scene_id": item.id,
                "full_4bands_mb": round(scene_4b_bytes / (1024 * 1024), 2),
                "full_all_raster_assets_mb": round(scene_all_bytes / (1024 * 1024), 2),
            }
        )

    return {
        "full_4bands_size_bytes": four_bands_bytes,
        "full_4bands_size_mb": round(four_bands_bytes / (1024 * 1024), 2),
        "full_4bands_size_gb": round(four_bands_bytes / (1024 ** 3), 4),
        "full_all_raster_assets_bytes": all_raster_assets_bytes,
        "full_all_raster_assets_mb": round(all_raster_assets_bytes / (1024 * 1024), 2),
        "full_all_raster_assets_gb": round(all_raster_assets_bytes / (1024 ** 3), 4),
        "per_scene": per_scene_details,
        "measurement_method": "HTTP_HEAD_ContentLength" if head_hits_4bands > 0 else "theoretical_fallback",
    }


def download_single_scene_band(
    signed_item,
    band_name: str,
    aoi_bbox_wgs84: List[float],
    out_path: Path,
) -> dict:
    """
    Lee mediante ventana COG únicamente los píxeles de la banda dentro del AOI
    y los guarda como GeoTIFF comprimido (sin alterar valores crudos DN).
    """
    href = signed_item.assets[band_name].href
    with rasterio.open(href) as src:
        bounds_native = transform_bounds(
            "EPSG:4326", src.crs, *aoi_bbox_wgs84, densify_pts=21
        )
        win = window_from_bounds(*bounds_native, transform=src.transform)
        win = win.round_offsets().round_lengths()
        win_transform = src.window_transform(win)

        data = src.read(1, window=win, boundless=True, fill_value=0)
        profile = src.profile.copy()
        profile.update(
            {
                "driver": "GTiff",
                "height": data.shape[0],
                "width": data.shape[1],
                "count": 1,
                "transform": win_transform,
                "nodata": 0,
                "compress": "deflate",
                "tiled": True,
                "blockxsize": 256,
                "blockysize": 256,
            }
        )
        # Eliminar metadatos específicos incompatibles si existieran
        profile.pop("photometric", None)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(data, 1)

        valid_pct = float(np.mean(data != 0) * 100.0)
        res_x, res_y = src.res
        return {
            "path": str(out_path.relative_to(PROJECT_ROOT).as_posix()),
            "original_crs": str(src.crs),
            "output_crs": str(src.crs),
            "width": int(data.shape[1]),
            "height": int(data.shape[0]),
            "dtype": str(data.dtype),
            "resolution_m": [float(res_x), float(res_y)],
            "bounds": [float(v) for v in rasterio.transform.array_bounds(data.shape[0], data.shape[1], win_transform)],
            "valid_pixel_pct": round(valid_pct, 4),
            "min_val": int(data.min()),
            "max_val": int(data.max()),
            "file_size_bytes": int(out_path.stat().st_size),
            "file_size_mb": round(out_path.stat().st_size / (1024 * 1024), 3),
        }


def download_mosaic_band(
    signed_items: List,
    band_name: str,
    aoi_bbox_wgs84: List[float],
    target_crs: str,
    out_path: Path,
) -> dict:
    """
    Lee por ventana COG cada cuadrícula MGRS que intersecta el AOI, la reproyecta
    en memoria al target_crs si es necesario y genera un mosaico limpio sobre el AOI.
    """
    aoi_bounds_target = transform_bounds(
        "EPSG:4326", target_crs, *aoi_bbox_wgs84, densify_pts=21
    )
    memfiles = []
    datasets = []
    original_crs_set = set()
    resampling = Resampling.nearest if band_name == "SCL" else Resampling.bilinear

    try:
        for item in signed_items:
            href = item.assets[band_name].href
            with rasterio.open(href) as src:
                original_crs_set.add(str(src.crs))
                target_res = src.res[0]
                if str(src.crs) != target_crs:
                    with WarpedVRT(
                        src,
                        crs=target_crs,
                        resolution=target_res,
                        resampling=resampling,
                    ) as vrt:
                        win = window_from_bounds(*aoi_bounds_target, transform=vrt.transform)
                        win = win.round_offsets().round_lengths()
                        data = vrt.read(1, window=win, boundless=True, fill_value=0)
                        win_transform = vrt.window_transform(win)
                        dtype = vrt.dtypes[0]
                else:
                    win = window_from_bounds(*aoi_bounds_target, transform=src.transform)
                    win = win.round_offsets().round_lengths()
                    data = src.read(1, window=win, boundless=True, fill_value=0)
                    win_transform = src.window_transform(win)
                    dtype = src.dtypes[0]

                mf = MemoryFile()
                ds = mf.open(
                    driver="GTiff",
                    height=data.shape[0],
                    width=data.shape[1],
                    count=1,
                    dtype=dtype,
                    crs=target_crs,
                    transform=win_transform,
                    nodata=0,
                )
                ds.write(data, 1)
                memfiles.append(mf)
                datasets.append(ds)

        mosaic_arr, mosaic_transform = rasterio_merge(
            datasets,
            bounds=aoi_bounds_target,
            nodata=0,
            method="first",
        )
        data = mosaic_arr[0]

        profile = {
            "driver": "GTiff",
            "height": data.shape[0],
            "width": data.shape[1],
            "count": 1,
            "dtype": str(data.dtype),
            "crs": target_crs,
            "transform": mosaic_transform,
            "nodata": 0,
            "compress": "deflate",
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
        }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(data, 1)

        valid_pct = float(np.mean(data != 0) * 100.0)
        res_x = abs(mosaic_transform.a)
        res_y = abs(mosaic_transform.e)
        return {
            "path": str(out_path.relative_to(PROJECT_ROOT).as_posix()),
            "original_crs": sorted(original_crs_set),
            "output_crs": target_crs,
            "width": int(data.shape[1]),
            "height": int(data.shape[0]),
            "dtype": str(data.dtype),
            "resolution_m": [float(res_x), float(res_y)],
            "bounds": [float(v) for v in rasterio.transform.array_bounds(data.shape[0], data.shape[1], mosaic_transform)],
            "valid_pixel_pct": round(valid_pct, 4),
            "min_val": int(data.min()),
            "max_val": int(data.max()),
            "file_size_bytes": int(out_path.stat().st_size),
            "file_size_mb": round(out_path.stat().st_size / (1024 * 1024), 3),
        }
    finally:
        for ds in datasets:
            ds.close()
        for mf in memfiles:
            mf.close()


def process_year(
    catalog: pystac_client.Client,
    year_str: str,
    period_cfg: dict,
    cfg: dict,
    aoi_proj,
    transformer,
) -> dict:
    """Consulta, selecciona y descarga las 4 bandas Sentinel-2 L2A para un año."""
    s2_cfg = cfg["sentinel2"]
    geo_cfg = cfg["geospatial"]
    aoi_bbox = geo_cfg["aoi_bbox_wgs84"]
    target_crs = geo_cfg["target_crs"]
    bands = s2_cfg["bands"]
    max_cloud = float(s2_cfg["max_cloud_cover"])

    start_date = period_cfg["start_date"]
    end_date = period_cfg["end_date"]
    date_range = f"{start_date}/{end_date}"

    print("\n" + "=" * 72)
    print(f"PROCESANDO SENTINEL-2 L2A — AÑO {year_str} ({period_cfg['label']})")
    print(f"Ventana temporal: {date_range} | Filtro nubosidad: < {max_cloud}%")
    print(f"AOI WGS84       : {aoi_bbox}")
    print("=" * 72)

    search = catalog.search(
        collections=[s2_cfg["collection"]],
        bbox=aoi_bbox,
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    items = list(search.items())
    print(f"[INFO] Ítems STAC encontrados con nubosidad < {max_cloud}%: {len(items)}")
    if not items:
        raise RuntimeError(
            f"No se encontraron escenas Sentinel-2 L2A para {year_str} ({date_range}) "
            f"con eo:cloud_cover < {max_cloud}%."
        )

    candidates = select_candidate_groups(items, aoi_proj, transformer, max_cloud)
    if not candidates:
        raise RuntimeError(
            f"Ninguna escena ni combinación de misma fecha cubrió el 100% del AOI para {year_str}."
        )

    print(f"[INFO] Candidatos con cobertura 100% del AOI: {len(candidates)}")
    year_dir = PROJECT_ROOT / cfg["paths"]["bronze"]["sentinel2_dir"] / year_str
    year_dir.mkdir(parents=True, exist_ok=True)

    gdal_env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF",
        "GDAL_HTTP_MULTIRANGE": "YES",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "GDAL_HTTP_MAX_RETRY": "5",
        "GDAL_HTTP_RETRY_DELAY": "2",
    }

    last_err = None
    for cand_idx, cand in enumerate(candidates, start=1):
        mode_str = "MOSAICO" if cand["is_mosaic"] else "ESCENA ÚNICA"
        scene_ids = [it.id for it in cand["items"]]
        print(
            f"\n[INFO] Evaluando candidato {cand_idx}/{len(candidates)} [{mode_str}]: "
            f"fecha={cand['capture_date']} | nubosidad_max={cand['max_cloud']:.2f}% | "
            f"cobertura_AOI={cand['coverage_ratio'] * 100:.2f}%"
        )
        for it in cand["items"]:
            print(
                f"       - {it.id} | MGRS={it.properties.get('s2:mgrs_tile')} | "
                f"cloud={it.properties.get('eo:cloud_cover'):.2f}% | "
                f"PB={it.properties.get('s2:processing_baseline')}"
            )

        try:
            signed_items = [planetary_computer.sign(it) for it in cand["items"]]
            band_results = {}
            with rasterio.Env(**gdal_env):
                for band in bands:
                    out_tif = year_dir / f"{band}.tif"
                    print(f"       Descargando banda {band} (ventana COG) -> {out_tif.name}...")
                    if cand["is_mosaic"]:
                        b_meta = download_mosaic_band(
                            signed_items, band, aoi_bbox, target_crs, out_tif
                        )
                    else:
                        b_meta = download_single_scene_band(
                            signed_items[0], band, aoi_bbox, out_tif
                        )
                    band_results[band] = b_meta

            # Validar que B04 tenga al menos 95% de píxeles no-cero reales sobre el AOI
            b04_valid = band_results["B04"]["valid_pixel_pct"]
            if b04_valid < 95.0:
                print(
                    f"[WARN] Candidato {scene_ids} tiene solo {b04_valid:.2f}% de píxeles válidos "
                    f"en B04 (posible borde nodata). Probando siguiente candidato..."
                )
                continue

            print("[INFO] Consultando volumen bruto de escenas completas (HTTP HEAD)...")
            volume_info = estimate_full_scenes_volume(signed_items, bands)

            cropped_bytes = sum(b["file_size_bytes"] for b in band_results.values())
            cropped_mb = round(cropped_bytes / (1024 * 1024), 3)

            scenes_metadata = []
            baselines = set()
            crs_codes = set()
            for it in cand["items"]:
                pb_str, req_offset, offset_dn = parse_processing_baseline(
                    it.properties.get("s2:processing_baseline")
                )
                baselines.add(pb_str)
                epsg = it.properties.get("proj:epsg")
                orig_crs = f"EPSG:{epsg}" if epsg else str(band_results["B04"]["original_crs"])
                crs_codes.add(orig_crs)
                scenes_metadata.append(
                    {
                        "stac_id": it.id,
                        "mgrs_tile": it.properties.get("s2:mgrs_tile"),
                        "capture_datetime_utc": it.datetime.isoformat(),
                        "cloud_cover_pct": float(it.properties.get("eo:cloud_cover", 0.0)),
                        "nodata_pixel_pct": float(it.properties.get("s2:nodata_pixel_percentage", 0.0)),
                        "s2_processing_baseline": pb_str,
                        "requires_pb04_offset_correction": req_offset,
                        "radiometric_offset_dn": offset_dn,
                        "original_crs": orig_crs,
                        "platform": it.properties.get("platform"),
                    }
                )

            primary_pb = scenes_metadata[0]["s2_processing_baseline"]
            _, any_req_offset, primary_offset_dn = parse_processing_baseline(primary_pb)
            original_crs_summary = (
                sorted(crs_codes)[0] if len(crs_codes) == 1 else sorted(crs_codes)
            )

            year_meta = {
                "year": int(year_str),
                "period_label": period_cfg["label"],
                "search_window": {"start_date": start_date, "end_date": end_date},
                "is_mosaic": cand["is_mosaic"],
                "scene_count": len(cand["items"]),
                "scene_ids": scene_ids,
                "mgrs_tiles": [s["mgrs_tile"] for s in scenes_metadata],
                "capture_date": cand["capture_date"],
                "capture_datetime_utc": scenes_metadata[0]["capture_datetime_utc"],
                "cloud_cover_pct": round(cand["mean_cloud"], 4),
                "max_scene_cloud_cover_pct": round(cand["max_cloud"], 4),
                "aoi_coverage_pct": round(cand["coverage_ratio"] * 100.0, 4),
                "s2_processing_baseline": primary_pb if len(baselines) == 1 else sorted(b or "" for b in baselines),
                "requires_pb04_offset_correction": any_req_offset,
                "radiometric_offset_dn": primary_offset_dn,
                "original_crs": original_crs_summary,
                "output_crs": band_results["B04"]["output_crs"],
                "estimated_full_scenes_volume": volume_info,
                "cropped_disk_size_bytes": cropped_bytes,
                "cropped_disk_size_mb": cropped_mb,
                "scenes": scenes_metadata,
                "bands": band_results,
            }

            print(
                f"[OK] Año {year_str} descargado correctamente | "
                f"Fecha: {year_meta['capture_date']} | Nubosidad: {year_meta['cloud_cover_pct']:.2f}% | "
                f"PB: {year_meta['s2_processing_baseline']} | "
                f"Dimensiones 10m: {band_results['B04']['width']}x{band_results['B04']['height']} px | "
                f"Peso recortado: {cropped_mb:.2f} MB | "
                f"Volumen bruto (4 bandas / granule completo): "
                f"{volume_info['full_4bands_size_mb']:.2f} MB / {volume_info['full_all_raster_assets_mb']:.2f} MB"
            )
            return year_meta

        except Exception as exc:
            last_err = exc
            print(f"[ERROR] Falló descarga del candidato {scene_ids}: {exc}")

    raise RuntimeError(
        f"No se pudo descargar ningún candidato válido para {year_str}. Último error: {last_err}"
    )


def main() -> int:
    cfg = load_config()
    stac_url = cfg["sentinel2"]["stac_url"]
    aoi_bbox = cfg["geospatial"]["aoi_bbox_wgs84"]
    target_crs = cfg["geospatial"]["target_crs"]
    metadata_path = PROJECT_ROOT / cfg["paths"]["bronze"]["sentinel2_metadata"]

    _, aoi_proj, transformer = build_aoi_geometries(aoi_bbox, target_crs)
    aoi_area_km2 = round(aoi_proj.area / 1e6, 2)
    print(f"[INFO] Conectando a Planetary Computer STAC API: {stac_url}")
    print(f"[INFO] Área geodésica del AOI en {target_crs}: {aoi_area_km2:.2f} km² ({aoi_area_km2 * 100:.0f} ha)")

    catalog = pystac_client.Client.open(stac_url)

    metadata_output = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stac_api_url": stac_url,
        "collection": cfg["sentinel2"]["collection"],
        "aoi_bbox_wgs84": aoi_bbox,
        "target_crs": target_crs,
        "aoi_area_km2": aoi_area_km2,
        "max_cloud_cover_filter": float(cfg["sentinel2"]["max_cloud_cover"]),
        "bands_downloaded": cfg["sentinel2"]["bands"],
        "years": {},
    }

    for year_str, period_cfg in cfg["sentinel2"]["periods"].items():
        year_meta = process_year(catalog, str(year_str), period_cfg, cfg, aoi_proj, transformer)
        metadata_output["years"][str(year_str)] = year_meta

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata_output, fh, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print(f"[OK] Metadatos consolidados guardados en: {metadata_path}")
    print("=" * 72 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
