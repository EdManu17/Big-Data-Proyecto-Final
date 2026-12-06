"""
Etapa 1 (Capa Bronze) — Script 03: Auditoría y validación integral de la capa Bronze.

Verifica:
1. Existencia, integridad CRC (zipfile.testzip), conteo exacto de 27,000 imágenes
   en las 10 clases esperadas y lectura muestral con Pillow (64x64 RGB) de
   EuroSAT_RGB.zip sin descomprimir en disco.
2. Existencia, legibilidad con rasterio, dimensiones en píxeles, CRS, tipos de
   dato y porcentaje de píxeles válidos de los GeoTIFFs recortados de Sentinel-2
   (B04, B03, B02, SCL) para T1 (2018) y T2 (2025), junto con metadata_escenas.json.
3. Emite un reporte estructurado en consola y en
   data/BigData_Tlaxcala/raw/bronze_audit_report.json.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Dict, List

import numpy as np
import rasterio
import yaml
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
SAMPLES_PER_CLASS = 10


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(f"No se encontró config.yaml en: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def audit_eurosat(cfg: dict) -> dict:
    zip_path = PROJECT_ROOT / cfg["paths"]["bronze"]["eurosat_zip"]
    expected_classes: Dict[str, int] = cfg["eurosat"]["expected_classes"]
    expected_total: int = int(cfg["eurosat"]["expected_total_images"])
    expected_size = tuple(cfg["eurosat"]["expected_image_size"])
    expected_channels = int(cfg["eurosat"]["expected_channels"])

    report = {
        "file_path": str(zip_path.relative_to(PROJECT_ROOT).as_posix()),
        "exists": zip_path.exists(),
        "size_bytes": 0,
        "size_mb": 0.0,
        "zip_crc_ok": False,
        "bad_zip_member": None,
        "expected_total_images": expected_total,
        "actual_total_images": 0,
        "class_counts": {},
        "class_validation_ok": False,
        "pillow_sample_check": {
            "samples_tested": 0,
            "samples_valid": 0,
            "errors": [],
        },
        "status": "FAIL",
    }

    if not zip_path.exists():
        return report

    size_bytes = zip_path.stat().st_size
    report["size_bytes"] = size_bytes
    report["size_mb"] = round(size_bytes / (1024 * 1024), 2)

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad_member = zf.testzip()
            report["bad_zip_member"] = bad_member
            report["zip_crc_ok"] = bad_member is None
            if bad_member is not None:
                return report

            class_counter: Counter = Counter()
            members_by_class: Dict[str, List[str]] = defaultdict(list)

            for name in zf.namelist():
                if name.endswith("/"):
                    continue
                pp = PurePosixPath(name)
                if any(p == "__MACOSX" or p.startswith(".") for p in pp.parts):
                    continue
                if pp.suffix.lower() not in {".jpg", ".jpeg"}:
                    continue
                if len(pp.parts) < 2:
                    continue
                cls_name = pp.parent.name
                class_counter[cls_name] += 1
                if len(members_by_class[cls_name]) < SAMPLES_PER_CLASS:
                    members_by_class[cls_name].append(name)

            report["actual_total_images"] = sum(class_counter.values())
            report["class_counts"] = dict(sorted(class_counter.items()))

            class_ok = (
                report["actual_total_images"] == expected_total
                and set(class_counter.keys()) == set(expected_classes.keys())
                and all(class_counter[c] == cnt for c, cnt in expected_classes.items())
            )
            report["class_validation_ok"] = class_ok

            # Validación muestral con Pillow (sin extraer a disco)
            tested = 0
            valid = 0
            sample_errors = []
            for cls_name in sorted(members_by_class.keys()):
                for member in members_by_class[cls_name]:
                    tested += 1
                    try:
                        raw_bytes = zf.read(member)
                        with Image.open(io.BytesIO(raw_bytes)) as img:
                            img.load()
                            w, h = img.size
                            mode_channels = len(img.getbands())
                            if (w, h) != expected_size or mode_channels != expected_channels:
                                sample_errors.append(
                                    f"{member}: esperado {expected_size}x{expected_channels}, "
                                    f"encontrado {(w, h)}x{mode_channels} ({img.mode})"
                                )
                            else:
                                valid += 1
                    except Exception as exc:
                        sample_errors.append(f"{member}: error Pillow ({exc})")

            report["pillow_sample_check"] = {
                "samples_tested": tested,
                "samples_valid": valid,
                "errors": sample_errors,
            }

            if report["zip_crc_ok"] and class_ok and tested > 0 and valid == tested:
                report["status"] = "PASS"

    except zipfile.BadZipFile:
        report["zip_crc_ok"] = False

    return report


def audit_sentinel2(cfg: dict) -> dict:
    s2_dir = PROJECT_ROOT / cfg["paths"]["bronze"]["sentinel2_dir"]
    meta_path = PROJECT_ROOT / cfg["paths"]["bronze"]["sentinel2_metadata"]
    bands = cfg["sentinel2"]["bands"]
    periods = cfg["sentinel2"]["periods"]

    report = {
        "metadata_file": str(meta_path.relative_to(PROJECT_ROOT).as_posix()),
        "metadata_exists": meta_path.exists(),
        "metadata_valid_json": False,
        "years": {},
        "total_cropped_disk_mb": 0.0,
        "total_estimated_full_4bands_mb": 0.0,
        "total_estimated_full_granules_gb": 0.0,
        "warnings": [],
        "status": "FAIL",
    }

    metadata_json = None
    if meta_path.exists():
        try:
            with meta_path.open("r", encoding="utf-8") as fh:
                metadata_json = json.load(fh)
            report["metadata_valid_json"] = True
        except Exception as exc:
            report["warnings"].append(f"Error leyendo metadata_escenas.json: {exc}")

    all_years_ok = True
    total_cropped_bytes = 0
    total_full_4b_mb = 0.0
    total_full_all_gb = 0.0

    for year_str in periods.keys():
        year_str = str(year_str)
        year_dir = s2_dir / year_str
        year_meta = (
            metadata_json.get("years", {}).get(year_str)
            if isinstance(metadata_json, dict)
            else None
        )

        year_audit = {
            "directory": str(year_dir.relative_to(PROJECT_ROOT).as_posix()),
            "directory_exists": year_dir.exists(),
            "scene_ids": year_meta.get("scene_ids") if year_meta else None,
            "is_mosaic": year_meta.get("is_mosaic") if year_meta else None,
            "capture_date": year_meta.get("capture_date") if year_meta else None,
            "cloud_cover_pct": year_meta.get("cloud_cover_pct") if year_meta else None,
            "s2_processing_baseline": year_meta.get("s2_processing_baseline") if year_meta else None,
            "requires_pb04_offset_correction": (
                year_meta.get("requires_pb04_offset_correction") if year_meta else None
            ),
            "original_crs": year_meta.get("original_crs") if year_meta else None,
            "estimated_full_4bands_mb": (
                year_meta.get("estimated_full_scenes_volume", {}).get("full_4bands_size_mb")
                if year_meta
                else None
            ),
            "estimated_full_granule_gb": (
                year_meta.get("estimated_full_scenes_volume", {}).get("full_all_raster_assets_gb")
                if year_meta
                else None
            ),
            "cropped_disk_size_mb": 0.0,
            "bands": {},
            "rgb_dimensions_aligned": False,
            "status": "FAIL",
        }

        if year_audit["estimated_full_4bands_mb"] is not None:
            total_full_4b_mb += float(year_audit["estimated_full_4bands_mb"])
        if year_audit["estimated_full_granule_gb"] is not None:
            total_full_all_gb += float(year_audit["estimated_full_granule_gb"])

        year_bytes = 0
        year_bands_ok = True
        rgb_shapes = set()

        for band in bands:
            tif_path = year_dir / f"{band}.tif"
            band_info = {
                "exists": tif_path.exists(),
                "readable": False,
                "size_bytes": 0,
                "size_mb": 0.0,
                "width": None,
                "height": None,
                "count": None,
                "dtype": None,
                "crs": None,
                "resolution_m": None,
                "bounds": None,
                "valid_pixel_pct": None,
                "min": None,
                "max": None,
                "mean": None,
                "error": None,
            }

            if not tif_path.exists():
                band_info["error"] = "Archivo no encontrado"
                year_bands_ok = False
                year_audit["bands"][band] = band_info
                continue

            fsize = tif_path.stat().st_size
            band_info["size_bytes"] = fsize
            band_info["size_mb"] = round(fsize / (1024 * 1024), 3)
            year_bytes += fsize

            try:
                with rasterio.open(tif_path) as src:
                    arr = src.read(1)
                    band_info["readable"] = True
                    band_info["width"] = int(src.width)
                    band_info["height"] = int(src.height)
                    band_info["count"] = int(src.count)
                    band_info["dtype"] = str(src.dtypes[0])
                    band_info["crs"] = str(src.crs)
                    band_info["resolution_m"] = [float(src.res[0]), float(src.res[1])]
                    band_info["bounds"] = [float(v) for v in src.bounds]

                    valid_mask = arr != 0
                    valid_pct = float(np.mean(valid_mask) * 100.0)
                    band_info["valid_pixel_pct"] = round(valid_pct, 4)
                    band_info["min"] = float(arr.min())
                    band_info["max"] = float(arr.max())
                    band_info["mean"] = round(float(arr[valid_mask].mean()), 2) if valid_mask.any() else 0.0

                    if src.width == 0 or src.height == 0 or valid_pct < 95.0:
                        year_bands_ok = False
                        band_info["error"] = f"Dimensiones o píxeles válidos insuficientes ({valid_pct:.2f}%)"

                    if band in {"B04", "B03", "B02"}:
                        rgb_shapes.add((src.height, src.width))
            except Exception as exc:
                band_info["error"] = str(exc)
                year_bands_ok = False

            year_audit["bands"][band] = band_info

        year_audit["cropped_disk_size_mb"] = round(year_bytes / (1024 * 1024), 3)
        total_cropped_bytes += year_bytes
        year_audit["rgb_dimensions_aligned"] = len(rgb_shapes) == 1

        if year_audit["requires_pb04_offset_correction"]:
            report["warnings"].append(
                f"Año {year_str}: s2:processing_baseline={year_audit['s2_processing_baseline']} "
                f"(>= 04.00) incluye offset radiométrico +1000 DN; aplicar corrección -1000 en Etapa 2."
            )

        if year_bands_ok and year_audit["rgb_dimensions_aligned"] and year_meta is not None:
            year_audit["status"] = "PASS"
        else:
            all_years_ok = False

        report["years"][year_str] = year_audit

    report["total_cropped_disk_mb"] = round(total_cropped_bytes / (1024 * 1024), 3)
    report["total_estimated_full_4bands_mb"] = round(total_full_4b_mb, 2)
    report["total_estimated_full_granules_gb"] = round(total_full_all_gb, 3)

    if report["metadata_exists"] and report["metadata_valid_json"] and all_years_ok:
        report["status"] = "PASS"

    return report


def print_console_report(audit: dict) -> None:
    eu = audit["eurosat"]
    s2 = audit["sentinel2"]

    print("\n" + "=" * 78)
    print("AUDITORÍA INTEGRAL — CAPA BRONZE (Data Lake Local)")
    print("=" * 78)
    print(f"Fecha auditoría (UTC) : {audit['audit_timestamp_utc']}")
    print(f"Estado Global         : {audit['overall_status']}")
    print(f"Peso total Bronze     : {audit['total_bronze_disk_mb']:.2f} MB")

    print("\n[1] EUROSAT RGB")
    print("-" * 78)
    print(f"  Ruta                : {eu['file_path']}")
    print(f"  Tamaño ZIP          : {eu['size_mb']:.2f} MB | CRC ZIP: {'OK' if eu['zip_crc_ok'] else 'FAIL'}")
    print(f"  Imágenes JPG        : {eu['actual_total_images']:,} / {eu['expected_total_images']:,}")
    p_chk = eu["pillow_sample_check"]
    print(f"  Muestra Pillow      : {p_chk['samples_valid']}/{p_chk['samples_tested']} válidas (64x64 RGB)")
    print(f"  Estado EuroSAT      : {eu['status']}")

    print("\n[2] SENTINEL-2 L2A (TLAXCALA — LA MALINCHE)")
    print("-" * 78)
    for year_str, ydata in s2["years"].items():
        b04 = ydata["bands"].get("B04", {})
        scl = ydata["bands"].get("SCL", {})
        print(f"  Año {year_str} [{ydata['status']}]:")
        print(f"    Escena(s) STAC    : {', '.join(ydata['scene_ids'] or [])} (mosaico={ydata['is_mosaic']})")
        print(f"    Fecha exacta      : {ydata['capture_date']} | Nubosidad: {ydata['cloud_cover_pct']}%")
        print(
            f"    Baseline (PB)     : {ydata['s2_processing_baseline']} "
            f"(offset +1000: {'SÍ -> restar 1000 en Etapa 2' if ydata['requires_pb04_offset_correction'] else 'NO'})"
        )
        print(f"    CRS               : {ydata['original_crs']}")
        print(
            f"    Dimensiones RGB   : {b04.get('width')}x{b04.get('height')} px (10m) | "
            f"SCL: {scl.get('width')}x{scl.get('height')} px (20m)"
        )
        print(
            f"    Volumen bruto est.: {ydata['estimated_full_4bands_mb']} MB (4 bandas) / "
            f"{ydata['estimated_full_granule_gb']} GB (granule completo)"
        )
        print(f"    Peso recortado    : {ydata['cropped_disk_size_mb']:.2f} MB en disco")

    if s2["warnings"]:
        print("\n[ADVERTENCIAS TÉCNICAS PARA ETAPA 2]")
        for w in s2["warnings"]:
            print(f"  * {w}")

    print("=" * 78 + "\n")


def main() -> int:
    cfg = load_config()
    audit_path = PROJECT_ROOT / cfg["paths"]["bronze"]["audit_report"]

    eurosat_report = audit_eurosat(cfg)
    sentinel2_report = audit_sentinel2(cfg)

    total_bronze_mb = round(
        eurosat_report["size_mb"] + sentinel2_report["total_cropped_disk_mb"], 2
    )
    overall_ok = (
        eurosat_report["status"] == "PASS" and sentinel2_report["status"] == "PASS"
    )

    audit_report = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_lake_bronze_root": cfg["paths"]["bronze"]["root"],
        "overall_status": "PASS" if overall_ok else "FAIL",
        "total_bronze_disk_mb": total_bronze_mb,
        "eurosat": eurosat_report,
        "sentinel2": sentinel2_report,
    }

    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", encoding="utf-8") as fh:
        json.dump(audit_report, fh, indent=2, ensure_ascii=False)

    print_console_report(audit_report)
    print(f"[INFO] Reporte JSON guardado en: {audit_path}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
