"""
Etapa 4 (Capa Gold / BigQuery Sandbox) — Script 06: Aplicación local de vistas SQL Gold.

Ejecuta de forma idempotente las 4 vistas analíticas definidas en
`02_procesamiento_bq/sql/02_gold_views.sql` sobre Google BigQuery Sandbox:
  1. `v_matriz_confusion`
  2. `v_deteccion_cambios`
  3. `v_matriz_transicion_hectareas`
  4. `v_alertas_alta_confianza`

Requisitos previos:
  - Haber ejecutado los notebooks de Etapa 3 y Etapa 4 en Google Colab GPU para
    poblar las tablas `eurosat_test_predictions` y `bitemporal_predictions` en
    BigQuery Sandbox (`bigdata-tlaxcala-lulc.landcover_tlaxcala`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Tuple

import yaml
from dotenv import load_dotenv
from google.cloud import bigquery


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
ENV_PATH = PROJECT_ROOT / ".env"
SQL_PATH = PROJECT_ROOT / "02_procesamiento_bq" / "sql" / "02_gold_views.sql"

GOLD_VIEWS = [
    "v_matriz_confusion",
    "v_deteccion_cambios",
    "v_matriz_transicion_hectareas",
    "v_alertas_alta_confianza",
]


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Carga la configuración global desde config.yaml."""
    if not config_path.exists():
        raise FileNotFoundError(f"No se encontró config.yaml en: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def init_bigquery_client(cfg: dict) -> Tuple[bigquery.Client, str, str]:
    """Inicializa el cliente de BigQuery Sandbox usando variables de `.env`."""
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
        raise FileNotFoundError(f"No se encontró el archivo de credenciales GCP: {cred_path}")

    client = bigquery.Client.from_service_account_json(
        str(cred_path), project=project_id, location=location
    )
    return client, project_id, dataset_id


def parse_sql_statements(sql_path: Path, project_id: str, dataset_id: str) -> List[str]:
    """Lee `02_gold_views.sql`, sustituye proyecto/dataset y separa por ';'."""
    if not sql_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo SQL Gold: {sql_path}")

    raw_sql = sql_path.read_text(encoding="utf-8")
    raw_sql = raw_sql.replace(
        "bigdata-tlaxcala-lulc.landcover_tlaxcala", f"{project_id}.{dataset_id}"
    )

    statements: List[str] = []
    for chunk in raw_sql.split(";"):
        lines = [line for line in chunk.splitlines() if not line.strip().startswith("--")]
        cleaned = "\n".join(lines).strip()
        if cleaned:
            statements.append(cleaned)
    return statements


def main() -> int:
    cfg = load_config()
    client, project_id, dataset_id = init_bigquery_client(cfg)
    statements = parse_sql_statements(SQL_PATH, project_id, dataset_id)

    print(f"[INFO] Aplicando {len(statements)} vistas Gold en `{project_id}.{dataset_id}`...")
    for idx, stmt in enumerate(statements, start=1):
        first_line = stmt.splitlines()[0]
        print(f"  [{idx}/{len(statements)}] Ejecutando: {first_line}")
        job = client.query(stmt)
        job.result()

    print("\n" + "=" * 78)
    print(f"VERIFICACIÓN DE VISTAS GOLD EN `{project_id}.{dataset_id}`")
    print("=" * 78)
    for view_name in GOLD_VIEWS:
        full_view = f"{project_id}.{dataset_id}.{view_name}"
        count_df = client.query(f"SELECT COUNT(*) AS n_rows FROM `{full_view}`").to_dataframe(
            create_bqstorage_client=False
        )
        n_rows = int(count_df["n_rows"].iloc[0])
        print(f"  [OK] {view_name:<32} -> {n_rows:>8,} filas")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
