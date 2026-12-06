"""
Etapa 2 (Capa Silver) — Script 01: Procesamiento de EuroSAT RGB a Apache Parquet.

Lee las 27,000 imágenes directamente desde `EuroSAT_RGB.zip` (Capa Bronze) sin
descomprimir ni modificar el archivo original. Por cada imagen:
  1. Valida apertura con Pillow y dimensiones exactas (64x64x3 RGB).
  2. Calcula `file_size_bytes`, `md5_hash` (detección de duplicados),
     estadísticas radiométricas RGB (`mean_r/g/b`, `std_r/g/b`, `brightness_mean`)
     e indicador de integridad `is_valid`.
  3. Genera una partición estratificada reproducible (`train` 70% = 18,900,
     `val` 15% = 4,050, `test` 15% = 4,050) usando `seed` de `config.yaml`.
  4. Persiste los metadatos en Apache Parquet (Snappy) respetando exactamente
     el esquema de `landcover_tlaxcala.eurosat_metadata`.
"""

from __future__ import annotations

import hashlib
import io
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Dict, List

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# Orden canónico de clases (Tabla 5.1 de PLANTEAMIENTO_PROYECTO.md)
EUROSAT_LABEL_TO_ID: Dict[str, int] = {
    "AnnualCrop": 0,
    "Forest": 1,
    "HerbaceousVegetation": 2,
    "Highway": 3,
    "Industrial": 4,
    "Pasture": 5,
    "PermanentCrop": 6,
    "Residential": 7,
    "River": 8,
    "SeaLake": 9,
}

EUROSAT_PARQUET_SCHEMA = pa.schema(
    [
        ("image_id", pa.string()),
        ("label", pa.string()),
        ("label_id", pa.int64()),
        ("split", pa.string()),
        ("storage_path", pa.string()),
        ("width", pa.int64()),
        ("height", pa.int64()),
        ("channels", pa.int64()),
        ("file_size_bytes", pa.int64()),
        ("md5_hash", pa.string()),
        ("mean_r", pa.float64()),
        ("mean_g", pa.float64()),
        ("mean_b", pa.float64()),
        ("std_r", pa.float64()),
        ("std_g", pa.float64()),
        ("std_b", pa.float64()),
        ("brightness_mean", pa.float64()),
        ("is_valid", pa.bool_()),
    ]
)


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Carga la configuración global desde config.yaml."""
    if not config_path.exists():
        raise FileNotFoundError(f"No se encontró config.yaml en: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def list_valid_zip_members(zf: zipfile.ZipFile) -> List[str]:
    """Lista de forma determinista las imágenes .jpg válidas dentro del ZIP."""
    members: List[str] = []
    for member_name in zf.namelist():
        if member_name.endswith("/"):
            continue
        posix_path = PurePosixPath(member_name)
        parts = posix_path.parts
        if any(p == "__MACOSX" or p.startswith(".") for p in parts):
            continue
        if posix_path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        if len(parts) < 2:
            continue
        members.append(member_name)
    members.sort()
    return members


def process_eurosat_zip(cfg: dict) -> pd.DataFrame:
    """Extrae metadatos y valida las 27,000 imágenes directamente desde el ZIP."""
    zip_path = PROJECT_ROOT / cfg["paths"]["bronze"]["eurosat_zip"]
    if not zip_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo ZIP de EuroSAT: {zip_path}")

    exp_w, exp_h = [int(v) for v in cfg["eurosat"]["expected_image_size"]]
    exp_c = int(cfg["eurosat"]["expected_channels"])
    exp_total = int(cfg["eurosat"]["expected_total_images"])

    records: List[dict] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = list_valid_zip_members(zf)
        if len(members) != exp_total:
            raise ValueError(
                f"Cantidad inesperada de imágenes en {zip_path}: "
                f"esperadas={exp_total}, encontradas={len(members)}"
            )

        print(f"[INFO] Procesando {len(members):,} imágenes directamente desde {zip_path.name}...")
        for member_name in tqdm(members, desc="Procesando EuroSAT", unit="img", ascii=True):
            posix_path = PurePosixPath(member_name)
            label = posix_path.parent.name
            if label not in EUROSAT_LABEL_TO_ID:
                raise ValueError(f"Clase inesperada encontrada en el ZIP: {label} ({member_name})")

            image_id = posix_path.stem
            label_id = EUROSAT_LABEL_TO_ID[label]
            storage_path = f"raw/eurosat_rgb/{label}/{posix_path.name}"

            raw_bytes = zf.read(member_name)
            file_size_bytes = len(raw_bytes)
            md5_hash = hashlib.md5(raw_bytes).hexdigest()

            width = 0
            height = 0
            channels = 0
            mean_r = np.nan
            mean_g = np.nan
            mean_b = np.nan
            std_r = np.nan
            std_g = np.nan
            std_b = np.nan
            brightness_mean = np.nan
            is_valid = False

            try:
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    img.load()
                    width, height = img.size
                    bands = img.getbands()
                    channels = len(bands)

                    if width == exp_w and height == exp_h and channels == exp_c:
                        arr = np.asarray(img.convert("RGB"), dtype=np.float64)
                        ch_means = arr.mean(axis=(0, 1))
                        ch_stds = arr.std(axis=(0, 1))
                        mean_r = float(ch_means[0])
                        mean_g = float(ch_means[1])
                        mean_b = float(ch_means[2])
                        std_r = float(ch_stds[0])
                        std_g = float(ch_stds[1])
                        std_b = float(ch_stds[2])
                        # Luminancia perceptual (ITU-R BT.601)
                        brightness_mean = float(
                            0.299 * mean_r + 0.587 * mean_g + 0.114 * mean_b
                        )
                        is_valid = bool(
                            np.isfinite(
                                [
                                    mean_r,
                                    mean_g,
                                    mean_b,
                                    std_r,
                                    std_g,
                                    std_b,
                                    brightness_mean,
                                ]
                            ).all()
                        )
            except Exception:
                is_valid = False

            records.append(
                {
                    "image_id": image_id,
                    "label": label,
                    "label_id": label_id,
                    "split": "",
                    "storage_path": storage_path,
                    "width": width,
                    "height": height,
                    "channels": channels,
                    "file_size_bytes": file_size_bytes,
                    "md5_hash": md5_hash,
                    "mean_r": mean_r,
                    "mean_g": mean_g,
                    "mean_b": mean_b,
                    "std_r": std_r,
                    "std_g": std_g,
                    "std_b": std_b,
                    "brightness_mean": brightness_mean,
                    "is_valid": is_valid,
                }
            )

    df = pd.DataFrame.from_records(records)

    # Verificar unicidad de image_id
    if df["image_id"].nunique() != len(df):
        raise ValueError("Se detectaron valores duplicados en image_id.")

    # Asignación de partición estratificada reproducible (70 / 15 / 15)
    seed = int(cfg["project"]["seed"])
    train_ratio = float(cfg["splits"]["train"])
    val_ratio = float(cfg["splits"]["val"])
    test_ratio = float(cfg["splits"]["test"])
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Las proporciones de splits deben sumar 1.0.")

    indices = np.arange(len(df))
    labels = df["label"].to_numpy()

    temp_size = round(val_ratio + test_ratio, 6)
    test_within_temp = test_ratio / (val_ratio + test_ratio)

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=temp_size,
        stratify=labels,
        random_state=seed,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=test_within_temp,
        stratify=labels[temp_idx],
        random_state=seed,
    )

    splits = np.empty(len(df), dtype=object)
    splits[train_idx] = "train"
    splits[val_idx] = "val"
    splits[test_idx] = "test"
    df["split"] = splits

    # Validaciones estrictas del split
    split_counts = df["split"].value_counts().to_dict()
    if (
        split_counts.get("train") != 18900
        or split_counts.get("val") != 4050
        or split_counts.get("test") != 4050
    ):
        raise AssertionError(f"Conteos de split inesperados: {split_counts}")

    # Ordenar columnas conforme al esquema oficial
    ordered_cols = [field.name for field in EUROSAT_PARQUET_SCHEMA]
    df = df[ordered_cols]
    return df


def save_parquet(df: pd.DataFrame, out_path: Path) -> None:
    """Guarda el DataFrame en Apache Parquet con compresión Snappy y esquema exacto."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, schema=EUROSAT_PARQUET_SCHEMA, preserve_index=False)
    pq.write_table(table, out_path, compression="snappy")


def print_summary(df: pd.DataFrame, zip_path: Path, parquet_path: Path) -> None:
    """Imprime un resumen de auditoría de la tabla Silver generada."""
    zip_mb = zip_path.stat().st_size / (1024 * 1024)
    pq_mb = parquet_path.stat().st_size / (1024 * 1024)
    total_rows = len(df)
    valid_rows = int(df["is_valid"].sum())
    unique_md5 = int(df["md5_hash"].nunique())
    duplicate_rows = total_rows - unique_md5

    print("\n" + "=" * 78)
    print("RESUMEN CAPA SILVER — eurosat_metadata.parquet")
    print("=" * 78)
    print(f"Archivo fuente (Bronze) : {zip_path} ({zip_mb:.2f} MB)")
    print(f"Archivo salida (Silver) : {parquet_path} ({pq_mb:.2f} MB, Snappy)")
    print(f"Total registros         : {total_rows:,}")
    print(f"Imágenes válidas        : {valid_rows:,} ({100.0 * valid_rows / total_rows:.2f}%)")
    print(f"Hashes MD5 únicos       : {unique_md5:,} (duplicados exactos: {duplicate_rows:,})")
    print("-" * 78)
    print("Distribución por partición (estratificada, seed=42):")
    for sp in ("train", "val", "test"):
        cnt = int((df["split"] == sp).sum())
        print(f"  - {sp:<6}: {cnt:>6,} ({100.0 * cnt / total_rows:5.1f}%)")
    print("-" * 78)
    print(
        f"{'ID':>2} {'Clase':<22} {'Total':>6} {'Train':>6} {'Val':>5} {'Test':>5} "
        f"{'R':>6} {'G':>6} {'B':>6}"
    )
    print("-" * 78)
    grouped = df.groupby(["label_id", "label"], sort=True)
    for (lid, lbl), grp in grouped:
        n_tr = int((grp["split"] == "train").sum())
        n_va = int((grp["split"] == "val").sum())
        n_te = int((grp["split"] == "test").sum())
        print(
            f"{lid:>2} {lbl:<22} {len(grp):>6,} {n_tr:>6,} {n_va:>5,} {n_te:>5,} "
            f"{grp['mean_r'].mean():>6.1f} {grp['mean_g'].mean():>6.1f} {grp['mean_b'].mean():>6.1f}"
        )
    print("=" * 78 + "\n")


def main() -> int:
    cfg = load_config()
    zip_path = PROJECT_ROOT / cfg["paths"]["bronze"]["eurosat_zip"]
    parquet_dir = PROJECT_ROOT / cfg["paths"]["silver"]["parquet_dir"]
    parquet_path = parquet_dir / "eurosat_metadata.parquet"

    df = process_eurosat_zip(cfg)
    save_parquet(df, parquet_path)
    print_summary(df, zip_path, parquet_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
