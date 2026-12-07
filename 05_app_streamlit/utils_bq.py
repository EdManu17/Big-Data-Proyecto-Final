"""
Utilidades de conexión y consulta a Google BigQuery Sandbox para la App Streamlit.

Características:
  - Soporte dual de autenticación:
      1. Streamlit Community Cloud: lee `st.secrets["gcp_service_account"]`.
      2. Entorno local: carga `.env` + `credentials/gcp-key.json` (y `config.yaml`).
  - Compatibilidad estricta con BigQuery Sandbox:
      TODAS las llamadas `.to_dataframe(...)` pasan `create_bqstorage_client=False`
      para evitar el error 403 `bigquery.readsessions.create`.
  - Caché de datos (`@st.cache_data(ttl=600)`) para baja latencia y consumo mínimo de cuota.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Tuple

import pandas as pd
import streamlit as st
import yaml
from dotenv import load_dotenv
from google.cloud import bigquery
from google.oauth2 import service_account


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
ENV_PATH = PROJECT_ROOT / ".env"

DEFAULT_PROJECT_ID = "bigdata-tlaxcala-lulc"
DEFAULT_DATASET_ID = "landcover_tlaxcala"
DEFAULT_LOCATION = "US"


def _load_yaml_defaults() -> Tuple[str, str]:
    """Lee dataset y ubicación por defecto desde config.yaml si existe."""
    if CONFIG_PATH.exists():
        try:
            with CONFIG_PATH.open("r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh) or {}
            bq_cfg = cfg.get("bigquery", {})
            return (
                str(bq_cfg.get("bq_dataset", DEFAULT_DATASET_ID)),
                str(bq_cfg.get("location", DEFAULT_LOCATION)),
            )
        except Exception:
            pass
    return DEFAULT_DATASET_ID, DEFAULT_LOCATION


def _try_get_streamlit_secret(key: str) -> Any:
    """Accede a st.secrets de forma segura incluso si no existe secrets.toml local."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        return None
    return None


@st.cache_resource(show_spinner=False)
def get_bigquery_client() -> Tuple[bigquery.Client, str, str, str]:
    """
    Inicializa y cachea el cliente de BigQuery Sandbox.

    Retorna:
        (client, project_id, dataset_id, auth_mode)
    """
    default_dataset, default_location = _load_yaml_defaults()

    # 1. Modo nube: Streamlit Community Cloud (`st.secrets["gcp_service_account"]`)
    sa_info = _try_get_streamlit_secret("gcp_service_account")
    if sa_info is not None:
        sa_dict = dict(sa_info)
        project_id = str(
            _try_get_streamlit_secret("GCP_PROJECT_ID")
            or sa_dict.get("project_id")
            or DEFAULT_PROJECT_ID
        ).strip()
        dataset_id = str(
            _try_get_streamlit_secret("BQ_DATASET") or default_dataset
        ).strip()
        location = str(
            _try_get_streamlit_secret("BQ_LOCATION") or default_location
        ).strip()

        credentials = service_account.Credentials.from_service_account_info(sa_dict)
        client = bigquery.Client(
            credentials=credentials,
            project=project_id,
            location=location,
        )
        return client, project_id, dataset_id, "Streamlit Cloud (st.secrets)"

    # 2. Modo local: fallback automático a `.env` + `credentials/gcp-key.json`
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)

    project_id = os.getenv("GCP_PROJECT_ID", DEFAULT_PROJECT_ID).strip()
    dataset_id = os.getenv("BQ_DATASET", default_dataset).strip()
    location = os.getenv("BQ_LOCATION", default_location).strip()
    cred_raw = os.getenv(
        "GOOGLE_APPLICATION_CREDENTIALS", "./credentials/gcp-key.json"
    ).strip()

    cred_path = Path(cred_raw)
    if not cred_path.is_absolute():
        cred_path = (PROJECT_ROOT / cred_path).resolve()

    if not cred_path.exists():
        raise FileNotFoundError(
            f"No se encontraron credenciales de GCP en '{cred_path}' ni en "
            "`st.secrets['gcp_service_account']`. Configura `.env` y "
            "`credentials/gcp-key.json` para ejecución local o agrega el secreto en Streamlit Cloud."
        )

    client = bigquery.Client.from_service_account_json(
        str(cred_path),
        project=project_id,
        location=location,
    )
    return client, project_id, dataset_id, "Local (.env + gcp-key.json)"


def _run_query_df(sql: str) -> pd.DataFrame:
    """Ejecuta una consulta SQL en BigQuery Sandbox sin Storage Read API."""
    client, _, _, _ = get_bigquery_client()
    return client.query(sql).to_dataframe(create_bqstorage_client=False)


def get_connection_metadata() -> dict[str, str]:
    """Devuelve metadatos seguros de la conexión activa (sin exponer secretos)."""
    _, project_id, dataset_id, auth_mode = get_bigquery_client()
    return {
        "project_id": project_id,
        "dataset_id": dataset_id,
        "auth_mode": auth_mode,
    }


def resolve_asset_path(relative_path: str | None) -> Path | None:
    """
    Resuelve una ruta relativa de activo (`assets/gradcam/...`) respecto a `05_app_streamlit/`.
    Retorna None si la ruta está vacía o no existe en disco.
    """
    if not relative_path or pd.isna(relative_path):
        return None
    rel_clean = str(relative_path).strip().replace("\\", "/")
    if not rel_clean:
        return None
    candidate = (APP_DIR / rel_clean).resolve()
    if candidate.exists() and candidate.is_file():
        return candidate
    return None


@st.cache_data(ttl=600, show_spinner="Consultando EDA y gobernanza del dataset en BigQuery...")
def load_eda_classes() -> pd.DataFrame:
    """Consulta la vista analítica `v_eda_clases` (balance, splits, MD5 y perfil RGB)."""
    _, project_id, dataset_id, _ = get_bigquery_client()
    sql = f"""
    SELECT
      label,
      label_id,
      total_imagenes,
      n_train,
      n_val,
      n_test,
      n_validas,
      hashes_md5_unicos,
      duplicados_md5_en_clase,
      pct_dataset,
      mean_r,
      mean_g,
      mean_b,
      avg_std_r,
      avg_std_g,
      avg_std_b,
      brightness_mean,
      avg_file_size_bytes
    FROM `{project_id}.{dataset_id}.v_eda_clases`
    ORDER BY label_id
    """
    return _run_query_df(sql)


@st.cache_data(ttl=600, show_spinner="Consultando métricas de evaluación CNN en BigQuery...")
def load_model_evaluation_metrics() -> pd.DataFrame:
    """Consulta la tabla Gold `model_evaluation_metrics`."""
    _, project_id, dataset_id, _ = get_bigquery_client()
    sql = f"""
    SELECT
      model_name,
      class_name,
      accuracy,
      precision_score,
      recall_score,
      f1_score,
      support,
      num_params,
      model_size_mb,
      train_time_sec,
      inference_ms_per_img,
      mcnemar_chi2,
      mcnemar_p_value,
      is_winner
    FROM `{project_id}.{dataset_id}.model_evaluation_metrics`
    ORDER BY
      CASE WHEN class_name = 'GLOBAL' THEN 0 ELSE 1 END,
      model_name,
      class_name
    """
    return _run_query_df(sql)


@st.cache_data(ttl=600, show_spinner="Consultando matriz de confusión en BigQuery...")
def load_confusion_matrix() -> pd.DataFrame:
    """Consulta la vista Gold `v_matriz_confusion`."""
    _, project_id, dataset_id, _ = get_bigquery_client()
    sql = f"""
    SELECT
      model_name,
      true_label,
      pred_label,
      conteo,
      total_clase_real,
      pct_fila,
      proporcion_fila
    FROM `{project_id}.{dataset_id}.v_matriz_confusion`
    ORDER BY model_name, true_label, pred_label
    """
    return _run_query_df(sql)


@st.cache_data(ttl=600, show_spinner="Consultando detección bitemporal de cambios en BigQuery...")
def load_change_detection() -> pd.DataFrame:
    """Consulta la vista Gold `v_deteccion_cambios` (1,401 celdas pareadas 2018 vs. 2025)."""
    _, project_id, dataset_id, _ = get_bigquery_client()
    sql = f"""
    SELECT
      tile_id,
      row_idx,
      col_idx,
      model_name,
      centroid_lat,
      centroid_lon,
      area_hectares,
      clase_2018,
      conf_2018,
      clase_2025,
      conf_2025,
      cambio_detectado,
      confianza_conjunta,
      top2_2018,
      top2_conf_2018,
      top3_2018,
      top3_conf_2018,
      top2_2025,
      top2_conf_2025,
      top3_2025,
      top3_conf_2025,
      gradcam_asset_2018,
      gradcam_asset_2025,
      macro_clase_2018,
      macro_clase_2025,
      cambio_macro,
      categoria_cambio
    FROM `{project_id}.{dataset_id}.v_deteccion_cambios`
    ORDER BY tile_id
    """
    return _run_query_df(sql)


@st.cache_data(ttl=600, show_spinner="Consultando matriz de transición en hectáreas...")
def load_transition_matrix() -> pd.DataFrame:
    """Consulta la vista Gold `v_matriz_transicion_hectareas`."""
    _, project_id, dataset_id, _ = get_bigquery_client()
    sql = f"""
    SELECT
      clase_2018,
      clase_2025,
      macro_clase_2018,
      macro_clase_2025,
      cambio_detectado,
      cambio_macro,
      categoria_cambio,
      num_celdas,
      hectareas_totales,
      confianza_conjunta_media
    FROM `{project_id}.{dataset_id}.v_matriz_transicion_hectareas`
    ORDER BY hectareas_totales DESC
    """
    return _run_query_df(sql)


@st.cache_data(ttl=600, show_spinner="Consultando alertas de alta confianza en BigQuery...")
def load_high_confidence_alerts() -> pd.DataFrame:
    """Consulta la vista Gold `v_alertas_alta_confianza` (cambio_macro=TRUE, conf>=0.80)."""
    _, project_id, dataset_id, _ = get_bigquery_client()
    sql = f"""
    SELECT
      tile_id,
      row_idx,
      col_idx,
      model_name,
      centroid_lat,
      centroid_lon,
      area_hectares,
      clase_2018,
      conf_2018,
      clase_2025,
      conf_2025,
      confianza_conjunta,
      macro_clase_2018,
      macro_clase_2025,
      categoria_cambio,
      prioridad_ambiental,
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
    FROM `{project_id}.{dataset_id}.v_alertas_alta_confianza`
    ORDER BY prioridad_ambiental ASC, confianza_conjunta DESC
    """
    return _run_query_df(sql)
