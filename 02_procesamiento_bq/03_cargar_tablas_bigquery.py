"""
Etapa 2 (Capa Silver -> Data Warehouse) — Script 03: Carga a Google BigQuery Sandbox.

Conecta a Google BigQuery Sandbox usando las variables definidas en `.env`
(`GCP_PROJECT_ID`, `BQ_DATASET`, `GOOGLE_APPLICATION_CREDENTIALS`) y carga:
  1. `eurosat_metadata.parquet` -> `{project}.{dataset}.eurosat_metadata`
     mediante `load_table_from_file` (WRITE_TRUNCATE, clusterizada por `label`).
  2. `tlaxcala_tiles.parquet` -> tabla staging temporal -> materialización
     DDL Sandbox-safe en `{project}.{dataset}.tlaxcala_tiles` clusterizada por
     `capture_year, tile_id`, convirtiendo las coordenadas WGS84 a columna nativa
     `GEOGRAPHY` mediante `ST_GEOGPOINT(centroid_lon, centroid_lat)`, seguido de
     limpieza automática de la tabla temporal.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Tuple

import yaml
from dotenv import load_dotenv
from google.cloud import bigquery


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
ENV_PATH = PROJECT_ROOT / ".env"


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Carga la configuración global desde config.yaml."""
    if not config_path.exists():
        raise FileNotFoundError(f"No se encontró config.yaml en: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def init_bigquery_client(cfg: dict) -> Tuple[bigquery.Client, str, str, str]:
    """Carga .env, valida credenciales y crea el cliente de BigQuery Sandbox."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)

    project_id = os.getenv("GCP_PROJECT_ID", "").strip()
    dataset_id = os.getenv("BQ_DATASET", cfg["bigquery"]["bq_dataset"]).strip()
    location = cfg["bigquery"].get("location", "US")
    cred_raw = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "./credentials/gcp-key.json").strip()

    if not project_id:
        raise ValueError("La variable de entorno GCP_PROJECT_ID no está definida en .env.")

    cred_path = Path(cred_raw)
    if not cred_path.is_absolute():
        cred_path = (PROJECT_ROOT / cred_path).resolve()

    if not cred_path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de credenciales GCP en: {cred_path}"
        )

    client = bigquery.Client.from_service_account_json(
        str(cred_path),
        project=project_id,
        location=location,
    )
    return client, project_id, dataset_id, location


def ensure_dataset_exists(
    client: bigquery.Client, project_id: str, dataset_id: str, location: str
) -> None:
    """Verifica que el dataset exista en BigQuery Sandbox (lo crea si no existe)."""
    full_dataset_id = f"{project_id}.{dataset_id}"
    dataset = bigquery.Dataset(full_dataset_id)
    dataset.location = location
    client.create_dataset(dataset, exists_ok=True)
    print(f"[OK] Dataset verificado en BigQuery: {full_dataset_id} (ubicación: {location})")


def load_eurosat_metadata(
    client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    table_name: str,
    parquet_path: Path,
) -> bigquery.Table:
    """Carga eurosat_metadata.parquet directamente en BigQuery clusterizada por label."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"No se encontró el Parquet de EuroSAT: {parquet_path}")

    table_id = f"{project_id}.{dataset_id}.{table_name}"
    job_config = bigquery.LoadJobConfig(
        source_format=bigquery.SourceFormat.PARQUET,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        clustering_fields=["label"],
    )

    print(f"[INFO] Cargando {parquet_path.name} -> {table_id} (WRITE_TRUNCATE, CLUSTER BY label)...")
    with parquet_path.open("rb") as fh:
        load_job = client.load_table_from_file(fh, table_id, job_config=job_config)
    load_job.result()

    table = client.get_table(table_id)
    print(
        f"[OK] {table_id} cargada: {table.num_rows:,} filas | "
        f"cluster={table.clustering_fields}"
    )
    return table


def load_tlaxcala_tiles_with_geography(
    client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    table_name: str,
    parquet_path: Path,
) -> bigquery.Table:
    """
    Carga tlaxcala_tiles.parquet en una tabla staging temporal y materializa la
    tabla definitiva con columna nativa GEOGRAPHY (ST_GEOGPOINT) y clustering
    por (capture_year, tile_id), eliminando al final la tabla staging.
    """
    if not parquet_path.exists():
        raise FileNotFoundError(f"No se encontró el Parquet de Tlaxcala: {parquet_path}")

    staging_table_id = f"{project_id}.{dataset_id}._tmp_{table_name}_staging"
    target_table_id = f"{project_id}.{dataset_id}.{table_name}"

    staging_config = bigquery.LoadJobConfig(
        source_format=bigquery.SourceFormat.PARQUET,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )

    print(f"[INFO] Subiendo {parquet_path.name} a tabla temporal {staging_table_id}...")
    try:
        with parquet_path.open("rb") as fh:
            staging_job = client.load_table_from_file(
                fh, staging_table_id, job_config=staging_config
            )
        staging_job.result()

        print(
            f"[INFO] Materializando {target_table_id} con tipo nativo GEOGRAPHY "
            f"(CLUSTER BY capture_year, tile_id)..."
        )
        materialize_sql = f"""
        CREATE OR REPLACE TABLE `{target_table_id}`
        CLUSTER BY capture_year, tile_id AS
        SELECT
            tile_uid,
            tile_id,
            row_idx,
            col_idx,
            capture_year,
            CAST(capture_date AS DATE) AS capture_date,
            centroid_lat,
            centroid_lon,
            ST_GEOGPOINT(centroid_lon, centroid_lat) AS geom,
            area_hectares,
            valid_pixel_pct,
            mean_r,
            mean_g,
            mean_b,
            storage_path
        FROM `{staging_table_id}`
        """
        query_job = client.query(materialize_sql)
        query_job.result()
    finally:
        client.delete_table(staging_table_id, not_found_ok=True)
        print(f"[OK] Tabla temporal limpiada: {staging_table_id}")

    table = client.get_table(target_table_id)
    geom_fields = [f for f in table.schema if f.name == "geom"]
    if not geom_fields or geom_fields[0].field_type != "GEOGRAPHY":
        raise AssertionError(
            f"La columna 'geom' no quedó con tipo GEOGRAPHY en {target_table_id}: {geom_fields}"
        )

    print(
        f"[OK] {target_table_id} cargada: {table.num_rows:,} filas | "
        f"cluster={table.clustering_fields} | geom={geom_fields[0].field_type}"
    )
    return table


def print_schema_summary(table: bigquery.Table) -> None:
    """Imprime un resumen estructurado del esquema en BigQuery."""
    print("-" * 78)
    print(f"Tabla: {table.full_table_id}")
    print(
        f"Filas: {table.num_rows:,} | Bytes lógicos: {table.num_bytes:,} | "
        f"Clusterización: {table.clustering_fields}"
    )
    cols = ", ".join(f"{f.name}:{f.field_type}" for f in table.schema)
    print(f"Esquema: {cols}")


def main() -> int:
    cfg = load_config()
    client, project_id, dataset_id, location = init_bigquery_client(cfg)
    ensure_dataset_exists(client, project_id, dataset_id, location)

    parquet_dir = PROJECT_ROOT / cfg["paths"]["silver"]["parquet_dir"]
    eurosat_parquet = parquet_dir / "eurosat_metadata.parquet"
    tlaxcala_parquet = parquet_dir / "tlaxcala_tiles.parquet"

    t_eurosat = load_eurosat_metadata(
        client=client,
        project_id=project_id,
        dataset_id=dataset_id,
        table_name=cfg["bigquery"]["tables"]["eurosat_metadata"],
        parquet_path=eurosat_parquet,
    )
    t_tlaxcala = load_tlaxcala_tiles_with_geography(
        client=client,
        project_id=project_id,
        dataset_id=dataset_id,
        table_name=cfg["bigquery"]["tables"]["tlaxcala_tiles"],
        parquet_path=tlaxcala_parquet,
    )

    print("\n" + "=" * 78)
    print("VERIFICACIÓN FINAL DE TABLAS SILVER EN GOOGLE BIGQUERY SANDBOX")
    print("=" * 78)
    print_schema_summary(t_eurosat)
    print_schema_summary(t_tlaxcala)
    print("=" * 78 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
