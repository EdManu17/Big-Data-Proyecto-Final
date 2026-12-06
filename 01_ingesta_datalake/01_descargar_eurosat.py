"""
Etapa 1 (Capa Bronze) — Script 01: Descarga y verificación de EuroSAT RGB.

Descarga EuroSAT_RGB.zip en la capa Bronze del Data Lake local desde mirrors
oficiales (Zenodo / DFKI / HuggingFace), soporta reanudación por rangos HTTP y
evita redescargar si el archivo ya existe e íntegro. Verifica CRC del archivo
ZIP y valida que existan exactamente 27,000 imágenes .jpg distribuidas en las
10 clases oficiales de EuroSAT.
"""

from __future__ import annotations

import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Dict, List, Tuple

import requests
import yaml
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
CHUNK_SIZE = 1024 * 1024  # 1 MB
REQUEST_TIMEOUT = 60


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Carga la configuración global desde config.yaml."""
    if not config_path.exists():
        raise FileNotFoundError(f"No se encontró config.yaml en: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def verify_eurosat_zip(
    zip_path: Path,
    expected_classes: Dict[str, int],
    expected_total: int,
) -> Tuple[bool, dict]:
    """
    Verifica la integridad del archivo ZIP sin corromperlo y comprueba el
    conteo exacto de imágenes .jpg por cada una de las 10 clases esperadas.
    """
    result = {
        "exists": zip_path.exists(),
        "size_bytes": 0,
        "size_mb": 0.0,
        "zip_crc_ok": False,
        "bad_file": None,
        "total_jpg_images": 0,
        "class_counts": {},
        "missing_classes": [],
        "unexpected_classes": [],
        "count_mismatches": {},
        "is_valid": False,
    }

    if not zip_path.exists():
        return False, result

    size_bytes = zip_path.stat().st_size
    result["size_bytes"] = size_bytes
    result["size_mb"] = round(size_bytes / (1024 * 1024), 2)

    if size_bytes == 0:
        return False, result

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad_file = zf.testzip()
            result["bad_file"] = bad_file
            result["zip_crc_ok"] = bad_file is None
            if bad_file is not None:
                return False, result

            class_counter: Counter = Counter()
            for member_name in zf.namelist():
                if member_name.endswith("/"):
                    continue
                posix_path = PurePosixPath(member_name)
                parts = posix_path.parts
                # Ignorar metadatos de macOS o archivos ocultos
                if any(p == "__MACOSX" or p.startswith(".") for p in parts):
                    continue
                if posix_path.suffix.lower() not in {".jpg", ".jpeg"}:
                    continue
                if len(parts) < 2:
                    continue
                class_name = posix_path.parent.name
                class_counter[class_name] += 1

            total_images = sum(class_counter.values())
            result["total_jpg_images"] = total_images
            result["class_counts"] = dict(sorted(class_counter.items()))

            expected_set = set(expected_classes.keys())
            found_set = set(class_counter.keys())
            result["missing_classes"] = sorted(expected_set - found_set)
            result["unexpected_classes"] = sorted(found_set - expected_set)

            mismatches = {}
            for cls_name, exp_count in expected_classes.items():
                actual_count = class_counter.get(cls_name, 0)
                if actual_count != exp_count:
                    mismatches[cls_name] = {
                        "expected": exp_count,
                        "actual": actual_count,
                    }
            result["count_mismatches"] = mismatches

            is_valid = (
                result["zip_crc_ok"]
                and total_images == expected_total
                and not result["missing_classes"]
                and not result["unexpected_classes"]
                and not mismatches
            )
            result["is_valid"] = is_valid
            return is_valid, result

    except zipfile.BadZipFile:
        result["zip_crc_ok"] = False
        return False, result


def download_file_with_resume(url: str, dest_path: Path) -> None:
    """
    Descarga un archivo de forma segura a un temporal .part con soporte de
    reanudación (HTTP Range) y renombrado atómico al finalizar.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    headers = {
        "User-Agent": "BigData-Tlaxcala-LULC-Ingestion/1.0 (Academic Research Pipeline)"
    }
    existing_size = part_path.stat().st_size if part_path.exists() else 0
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    with requests.get(
        url, headers=headers, stream=True, timeout=REQUEST_TIMEOUT, allow_redirects=True
    ) as resp:
        # Si el servidor no soporta Range o responde 416, reiniciar descarga limpia
        if resp.status_code == 416:
            part_path.unlink(missing_ok=True)
            existing_size = 0
            headers.pop("Range", None)
            resp.close()
            download_file_with_resume(url, dest_path)
            return

        resp.raise_for_status()

        if resp.status_code == 206 and existing_size > 0:
            mode = "ab"
            content_length = int(resp.headers.get("Content-Length", 0))
            total_size = existing_size + content_length if content_length else None
            initial_pos = existing_size
            print(f"  -> Reanudando descarga desde {existing_size / (1024 * 1024):.2f} MB...")
        else:
            mode = "wb"
            content_length = int(resp.headers.get("Content-Length", 0))
            total_size = content_length if content_length else None
            initial_pos = 0

        with part_path.open(mode) as out_fh, tqdm(
            total=total_size,
            initial=initial_pos,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="Descargando EuroSAT_RGB.zip",
            ascii=True,
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    out_fh.write(chunk)
                    pbar.update(len(chunk))

    if dest_path.exists():
        dest_path.unlink()
    part_path.replace(dest_path)


def print_verification_summary(zip_path: Path, report: dict, expected_classes: Dict[str, int]) -> None:
    """Imprime un reporte limpio del resultado de verificación de EuroSAT."""
    print("\n" + "=" * 72)
    print("RESUMEN DE VERIFICACIÓN — EuroSAT RGB (Capa Bronze)")
    print("=" * 72)
    print(f"Archivo            : {zip_path}")
    print(f"Tamaño en disco    : {report['size_mb']:.2f} MB ({report['size_bytes']:,} bytes)")
    print(f"Integridad ZIP CRC : {'OK' if report['zip_crc_ok'] else 'ERROR'}")
    print(f"Total imágenes JPG : {report['total_jpg_images']:,}")
    print("-" * 72)
    print(f"{'Clase':<25} {'Esperadas':>10} {'Encontradas':>12} {'Estado':>10}")
    print("-" * 72)
    for cls_name, exp_cnt in expected_classes.items():
        actual_cnt = report["class_counts"].get(cls_name, 0)
        status = "OK" if actual_cnt == exp_cnt else "ERROR"
        print(f"{cls_name:<25} {exp_cnt:>10,} {actual_cnt:>12,} {status:>10}")
    if report["unexpected_classes"]:
        print(f"Clases inesperadas : {report['unexpected_classes']}")
    print("=" * 72)
    print(f"RESULTADO FINAL    : {'PASS' if report['is_valid'] else 'FAIL'}")
    print("=" * 72 + "\n")


def main() -> int:
    cfg = load_config()
    eurosat_zip = PROJECT_ROOT / cfg["paths"]["bronze"]["eurosat_zip"]
    expected_classes: Dict[str, int] = cfg["eurosat"]["expected_classes"]
    expected_total: int = int(cfg["eurosat"]["expected_total_images"])
    download_urls: List[str] = cfg["eurosat"]["download_urls"]

    print(f"[INFO] Verificando existencia previa de: {eurosat_zip}")
    if eurosat_zip.exists():
        is_valid, report = verify_eurosat_zip(eurosat_zip, expected_classes, expected_total)
        if is_valid:
            print("[OK] EuroSAT_RGB.zip ya existe y pasó todas las verificaciones. Se omite redescarga.")
            print_verification_summary(eurosat_zip, report, expected_classes)
            return 0
        print("[WARN] El archivo existente no superó la verificación de integridad. Se descargará nuevamente.")
        eurosat_zip.unlink(missing_ok=True)

    last_error = None
    for idx, url in enumerate(download_urls, start=1):
        print(f"\n[INFO] Intento {idx}/{len(download_urls)} — Descargando desde:\n       {url}")
        try:
            download_file_with_resume(url, eurosat_zip)
            print("[INFO] Descarga completada. Ejecutando verificación de integridad ZIP y conteo de clases...")
            is_valid, report = verify_eurosat_zip(eurosat_zip, expected_classes, expected_total)
            print_verification_summary(eurosat_zip, report, expected_classes)
            if is_valid:
                return 0
            print("[WARN] El archivo descargado no cumple la estructura esperada. Probando siguiente mirror...")
            eurosat_zip.unlink(missing_ok=True)
            eurosat_zip.with_suffix(".zip.part").unlink(missing_ok=True)
        except Exception as exc:
            last_error = exc
            print(f"[ERROR] Falló la descarga desde {url}: {exc}")
            # Limpiar archivo parcial si el error no es recuperable en el siguiente mirror
            eurosat_zip.with_suffix(".zip.part").unlink(missing_ok=True)

    print(f"[FATAL] No se pudo obtener un EuroSAT_RGB.zip válido tras probar {len(download_urls)} fuentes.")
    if last_error:
        print(f"        Último error: {last_error}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
