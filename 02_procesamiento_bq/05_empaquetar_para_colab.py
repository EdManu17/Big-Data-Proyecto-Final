"""
Etapa 2 -> Etapa 3/4 (Empaquetado para Google Colab GPU) — Script 05.

Comprime los 2,802 parches PNG de Tlaxcala (`2018/` y `2025/`) ubicados en
`data/BigData_Tlaxcala/silver/tiles_tlaxcala/` en un único archivo
`data/BigData_Tlaxcala/silver/tlaxcala_tiles_png.zip` usando rutas internas POSIX
(`2018/{tile_id}.png` y `2025/{tile_id}.png`) para copia ultrarrápida al SSD
`/content/` de Google Colab.

Al finalizar, valida la integridad del ZIP e imprime la lista exacta y el peso
en MB de los 4 archivos que se deben subir a Google Drive (`/BigData_Tlaxcala/`).
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import pyarrow.parquet as pq
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Carga la configuración global desde config.yaml."""
    if not config_path.exists():
        raise FileNotFoundError(f"No se encontró config.yaml en: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def collect_tile_pngs(tiles_dir: Path, years: Tuple[str, ...] = ("2018", "2025")) -> List[Tuple[Path, str]]:
    """Recolecta ordenadamente todos los PNG de 2018/ y 2025/ con arcname POSIX."""
    items: List[Tuple[Path, str]] = []
    for year in years:
        year_dir = tiles_dir / year
        if not year_dir.exists():
            raise FileNotFoundError(f"No existe la carpeta de parches para {year}: {year_dir}")
        pngs = sorted(year_dir.glob("*.png"))
        if not pngs:
            raise FileNotFoundError(f"No se encontraron archivos PNG en: {year_dir}")
        for png_path in pngs:
            arcname = f"{year}/{png_path.name}"
            items.append((png_path, arcname))
    return items


def package_tiles_zip(tiles_dir: Path, output_zip: Path, expected_count: int) -> Dict[str, int]:
    """Genera `tlaxcala_tiles_png.zip` y valida su integridad."""
    items = collect_tile_pngs(tiles_dir)
    if len(items) != expected_count:
        raise ValueError(
            f"Conteo de parches PNG ({len(items)}) no coincide con "
            f"tlaxcala_tiles.parquet ({expected_count})."
        )

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = output_zip.with_suffix(".zip.tmp")

    counts_by_year: Dict[str, int] = {"2018": 0, "2025": 0}
    with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for png_path, arcname in items:
            zf.write(png_path, arcname=arcname)
            year = arcname.split("/", 1)[0]
            counts_by_year[year] = counts_by_year.get(year, 0) + 1

    # Validación de integridad del archivo generado
    with zipfile.ZipFile(tmp_zip, mode="r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            tmp_zip.unlink(missing_ok=True)
            raise zipfile.BadZipFile(f"Entrada corrupta en ZIP generado: {bad_member}")
        namelist = zf.namelist()
        if len(namelist) != expected_count:
            tmp_zip.unlink(missing_ok=True)
            raise AssertionError(
                f"El ZIP contiene {len(namelist)} entradas, se esperaban {expected_count}."
            )

    tmp_zip.replace(output_zip)
    return counts_by_year


def format_mb(path: Path) -> float:
    """Devuelve el peso de un archivo en MB decimales (MiB exactos = bytes / 1024^2)."""
    return path.stat().st_size / (1024.0 * 1024.0)


def main() -> int:
    cfg = load_config()

    eurosat_zip = PROJECT_ROOT / cfg["paths"]["bronze"]["eurosat_zip"]
    silver_root = PROJECT_ROOT / cfg["paths"]["silver"]["root"]
    parquet_dir = PROJECT_ROOT / cfg["paths"]["silver"]["parquet_dir"]
    tiles_dir = PROJECT_ROOT / cfg["paths"]["silver"]["tiles_dir"]

    eurosat_parquet = parquet_dir / "eurosat_metadata.parquet"
    tlaxcala_parquet = parquet_dir / "tlaxcala_tiles.parquet"
    output_zip = silver_root / "tlaxcala_tiles_png.zip"

    # Validar conteo exacto contra tlaxcala_tiles.parquet
    if not tlaxcala_parquet.exists():
        raise FileNotFoundError(f"No se encontró: {tlaxcala_parquet}")
    expected_tiles = pq.read_metadata(tlaxcala_parquet).num_rows

    print(f"[INFO] Empaquetando {expected_tiles:,} parches PNG desde {tiles_dir} ...")
    counts = package_tiles_zip(tiles_dir, output_zip, expected_count=expected_tiles)
    print(
        f"[OK] ZIP generado y verificado: {output_zip} "
        f"(2018={counts['2018']:,}, 2025={counts['2025']:,}, total={sum(counts.values()):,})"
    )

    upload_files = [
        (
            "EuroSAT_RGB.zip",
            eurosat_zip,
            "/BigData_Tlaxcala/raw/eurosat_rgb/EuroSAT_RGB.zip",
        ),
        (
            "tlaxcala_tiles_png.zip",
            output_zip,
            "/BigData_Tlaxcala/silver/tlaxcala_tiles_png.zip",
        ),
        (
            "eurosat_metadata.parquet",
            eurosat_parquet,
            "/BigData_Tlaxcala/silver/parquet/eurosat_metadata.parquet",
        ),
        (
            "tlaxcala_tiles.parquet",
            tlaxcala_parquet,
            "/BigData_Tlaxcala/silver/parquet/tlaxcala_tiles.parquet",
        ),
    ]

    print("\n" + "=" * 92)
    print("ARCHIVOS LISTOS PARA SUBIR A GOOGLE DRIVE (/BigData_Tlaxcala/)")
    print("=" * 92)
    print(f"{'#':<3} {'Archivo':<28} {'Tamaño (MB)':>12}  {'Ruta recomendada en Google Drive'}")
    print("-" * 92)
    total_mb = 0.0
    for idx, (name, local_path, drive_dest) in enumerate(upload_files, start=1):
        if not local_path.exists():
            raise FileNotFoundError(f"Falta archivo obligatorio para Colab: {local_path}")
        size_mb = format_mb(local_path)
        total_mb += size_mb
        print(f"{idx:<3} {name:<28} {size_mb:>10.2f} MB  {drive_dest}")
    print("-" * 92)
    print(f"{'TOTAL':<32} {total_mb:>10.2f} MB")
    print("=" * 92)
    print(
        "\nNota: También se recomienda subir `credentials/gcp-key.json` a "
        "`/BigData_Tlaxcala/credentials/gcp-key.json` (o cargarlo manualmente al "
        "iniciar Colab) para la escritura directa a BigQuery Sandbox."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
