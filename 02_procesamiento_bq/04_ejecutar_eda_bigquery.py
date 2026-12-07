"""
Etapa 2 (EDA en BigQuery Sandbox) — Script 04: Ejecución de consultas EDA y figuras HD.

Ejecuta las sentencias definidas en `02_procesamiento_bq/sql/01_eda_queries.sql`
directamente contra Google BigQuery Sandbox:
  1. Crea/actualiza la vista `landcover_tlaxcala.v_eda_clases`.
  2. Ejecuta auditorías de integridad de `eurosat_metadata` y `tlaxcala_tiles`,
     emparejamiento 1:1 y extensión espacial con `ST_BOUNDINGBOX(ST_UNION_AGG(geom))`.
  3. Persiste el resumen completo en `data/BigData_Tlaxcala/silver/eda_summary.json`.
  4. Genera dos figuras limpias en 300 DPI en `reporte/figuras/`:
     - `eda_eurosat_clases_rgb.png`
     - `eda_tlaxcala_calibracion_rgb.png`
"""

from __future__ import annotations

import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from dotenv import load_dotenv
from google.cloud import bigquery


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
ENV_PATH = PROJECT_ROOT / ".env"
SQL_PATH = PROJECT_ROOT / "02_procesamiento_bq" / "sql" / "01_eda_queries.sql"


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Carga la configuración global desde config.yaml."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def init_bigquery_client(cfg: dict) -> Tuple[bigquery.Client, str, str]:
    """Inicializa el cliente de BigQuery Sandbox desde .env."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)

    project_id = os.getenv("GCP_PROJECT_ID", "").strip()
    dataset_id = os.getenv("BQ_DATASET", cfg["bigquery"]["bq_dataset"]).strip()
    location = cfg["bigquery"].get("location", "US")
    cred_raw = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "./credentials/gcp-key.json").strip()

    if not project_id:
        raise ValueError("GCP_PROJECT_ID no está configurado en .env.")

    cred_path = Path(cred_raw)
    if not cred_path.is_absolute():
        cred_path = (PROJECT_ROOT / cred_path).resolve()

    client = bigquery.Client.from_service_account_json(
        str(cred_path), project=project_id, location=location
    )
    return client, project_id, dataset_id


def parse_sql_statements(sql_path: Path, project_id: str, dataset_id: str) -> List[str]:
    """Lee el archivo SQL, adapta proyecto/dataset y separa sentencias por ';'."""
    raw_sql = sql_path.read_text(encoding="utf-8")
    raw_sql = raw_sql.replace(
        "bigdata-tlaxcala-lulc.landcover_tlaxcala", f"{project_id}.{dataset_id}"
    )

    statements: List[str] = []
    for chunk in raw_sql.split(";"):
        lines = [
            line for line in chunk.splitlines() if not line.strip().startswith("--")
        ]
        cleaned = "\n".join(lines).strip()
        if cleaned:
            statements.append(cleaned)
    return statements


def json_default(obj: Any) -> Any:
    """Serializador auxiliar para tipos de fecha y NumPy/Pandas."""
    if isinstance(obj, (datetime.date, datetime.datetime)):
        return obj.isoformat()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if pd.isna(obj):
        return None
    return str(obj)


def plot_eurosat_eda(df_classes: pd.DataFrame, out_path: Path) -> None:
    """Genera `eda_eurosat_clases_rgb.png` (300 DPI): splits por clase + perfil RGB."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)

    df_plot = df_classes.sort_values("label_id", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    labels = df_plot["label"].tolist()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 5.6), sharey=True, gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # Panel A: Distribución de clases por partición estratificada (train / val / test)
    n_train = df_plot["n_train"].to_numpy()
    n_val = df_plot["n_val"].to_numpy()
    n_test = df_plot["n_test"].to_numpy()

    ax1.barh(y_pos, n_train, color="#1f4e79", edgecolor="white", height=0.68, label="Train (70%)")
    ax1.barh(
        y_pos,
        n_val,
        left=n_train,
        color="#2e8b57",
        edgecolor="white",
        height=0.68,
        label="Val (15%)",
    )
    ax1.barh(
        y_pos,
        n_test,
        left=n_train + n_val,
        color="#d97706",
        edgecolor="white",
        height=0.68,
        label="Test (15%)",
    )

    for i, total in enumerate(df_plot["total_imagenes"].to_numpy()):
        ax1.text(
            total + 45,
            i,
            f"{int(total):,}",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#222222",
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 3450)
    ax1.set_xlabel("Número de imágenes (total = 27,000)", fontsize=10, fontweight="bold")
    ax1.set_title(
        "A) Balance de clases y partición estratificada (seed=42)",
        fontsize=11,
        fontweight="bold",
        pad=26,
    )
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8.8,
    )
    ax1.grid(axis="y", visible=False)

    # Panel B: Perfil radiométrico medio RGB por clase (escala uint8 0-255)
    bar_h = 0.24
    ax2.barh(
        y_pos - bar_h,
        df_plot["mean_r"],
        height=bar_h,
        color="#c0392b",
        alpha=0.9,
        label="Rojo (B04)",
    )
    ax2.barh(
        y_pos,
        df_plot["mean_g"],
        height=bar_h,
        color="#27ae60",
        alpha=0.9,
        label="Verde (B03)",
    )
    ax2.barh(
        y_pos + bar_h,
        df_plot["mean_b"],
        height=bar_h,
        color="#2980b9",
        alpha=0.9,
        label="Azul (B02)",
    )

    max_rgb = float(
        max(df_plot["mean_r"].max(), df_plot["mean_g"].max(), df_plot["mean_b"].max())
    )
    ax2.set_xlim(0, max(160.0, max_rgb * 1.18))
    ax2.set_xlabel("Intensidad media por canal RGB (0–255)", fontsize=10, fontweight="bold")
    ax2.set_title(
        "B) Perfil radiométrico promedio RGB por clase",
        fontsize=11,
        fontweight="bold",
        pad=26,
    )
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8.8,
    )
    ax2.grid(axis="y", visible=False)

    fig.suptitle(
        "Análisis Exploratorio en BigQuery Sandbox — Dataset EuroSAT RGB (v_eda_clases)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_tlaxcala_calibration_eda(
    df_tiles: pd.DataFrame, df_year_summary: pd.DataFrame, out_path: Path
) -> None:
    """
    Genera `eda_tlaxcala_calibracion_rgb.png` (300 DPI): comparativa de distribuciones
    RGB 2018 (PB 02.12) vs. 2025 (PB 05.11 corregido -1000 DN) en las celdas pareadas.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)

    t18 = df_tiles[df_tiles["capture_year"] == 2018]
    t25 = df_tiles[df_tiles["capture_year"] == 2025]
    n_pairs = len(t18)

    channels = [
        ("mean_r", "Canal Rojo (B04)", "#c0392b"),
        ("mean_g", "Canal Verde (B03)", "#27ae60"),
        ("mean_b", "Canal Azul (B02)", "#2980b9"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.8), sharey=True)

    for ax, (col, title, accent_color) in zip(axes, channels):
        vals_18 = t18[col].to_numpy()
        vals_25 = t25[col].to_numpy()
        m18, s18 = float(vals_18.mean()), float(vals_18.std())
        m25, s25 = float(vals_25.mean()), float(vals_25.std())
        delta = m25 - m18

        sns.histplot(
            vals_18,
            bins=32,
            stat="density",
            kde=True,
            color="#1f4e79",
            alpha=0.32,
            edgecolor="white",
            line_kws={"linewidth": 2.0},
            label=f"2018 (PB 02.12)\nμ={m18:.1f}, σ={s18:.1f}",
            ax=ax,
        )
        sns.histplot(
            vals_25,
            bins=32,
            stat="density",
            kde=True,
            color="#d95f02",
            alpha=0.32,
            edgecolor="white",
            line_kws={"linewidth": 2.0, "linestyle": "--"},
            label=f"2025 (PB 05.11 corr.)\nμ={m25:.1f}, σ={s25:.1f}",
            ax=ax,
        )

        ax.axvline(m18, color="#1f4e79", linestyle="-", linewidth=1.4, alpha=0.85)
        ax.axvline(m25, color="#d95f02", linestyle="--", linewidth=1.4, alpha=0.85)

        ax.set_title(f"{title}\nΔ(2025 − 2018) = {delta:+.2f} u8", fontsize=10.5, fontweight="bold", color=accent_color)
        ax.set_xlabel("Intensidad media del parche (uint8, 0–255)", fontsize=9.5)
        ax.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92)

    axes[0].set_ylabel("Densidad de probabilidad", fontsize=10, fontweight="bold")

    ha_total = float(df_year_summary.loc[df_year_summary["capture_year"] == 2018, "hectareas_totales"].iloc[0])
    fig.suptitle(
        f"Consistencia Radiométrica Post-Calibración — Tlaxcala 2018 vs. 2025 "
        f"({n_pairs:,} celdas pareadas, {ha_total:,.2f} ha; corrección PB 05.11 = −1000 DN)",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    client, project_id, dataset_id = init_bigquery_client(cfg)

    statements = parse_sql_statements(SQL_PATH, project_id, dataset_id)
    if len(statements) != 7:
        raise ValueError(
            f"Se esperaban 7 sentencias SQL en {SQL_PATH.name}, se encontraron {len(statements)}."
        )

    print(f"[INFO] Ejecutando {len(statements)} sentencias SQL en BigQuery Sandbox ({project_id}.{dataset_id})...")

    # 1. Crear/reemplazar vista v_eda_clases
    client.query(statements[0]).result()
    view_id = f"{project_id}.{dataset_id}.v_eda_clases"
    view_obj = client.get_table(view_id)
    print(f"[OK] Vista verificada en BigQuery: {view_obj.full_table_id} (tipo={view_obj.table_type})")

    # 2-7. Ejecutar consultas analíticas de EDA
    df_eurosat_audit = client.query(statements[1]).to_dataframe(create_bqstorage_client=False)
    df_eurosat_dups = client.query(statements[2]).to_dataframe(create_bqstorage_client=False)
    df_v_eda_clases = client.query(statements[3]).to_dataframe(create_bqstorage_client=False)
    df_tlaxcala_years = client.query(statements[4]).to_dataframe(create_bqstorage_client=False)
    df_tlaxcala_pairing = client.query(statements[5]).to_dataframe(create_bqstorage_client=False)
    df_tlaxcala_bbox = client.query(statements[6]).to_dataframe(create_bqstorage_client=False)

    # Extraer distribuciones por celda de tlaxcala_tiles desde BigQuery para la figura de calibración
    tiles_rgb_sql = f"""
    SELECT tile_id, capture_year, mean_r, mean_g, mean_b, valid_pixel_pct
    FROM `{project_id}.{dataset_id}.tlaxcala_tiles`
    """
    df_tiles_rgb = client.query(tiles_rgb_sql).to_dataframe(create_bqstorage_client=False)

    # Construir resumen JSON completo
    summary = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "bigquery_project": project_id,
        "bigquery_dataset": dataset_id,
        "view_verified": {
            "full_table_id": view_obj.full_table_id,
            "table_type": view_obj.table_type,
        },
        "eurosat_audit": df_eurosat_audit.iloc[0].to_dict(),
        "eurosat_md5_duplicates": df_eurosat_dups.iloc[0].to_dict(),
        "eurosat_classes": df_v_eda_clases.to_dict(orient="records"),
        "tlaxcala_by_year": df_tlaxcala_years.to_dict(orient="records"),
        "tlaxcala_pairing": df_tlaxcala_pairing.iloc[0].to_dict(),
        "tlaxcala_spatial_extent": df_tlaxcala_bbox.iloc[0].to_dict(),
    }

    summary_path = PROJECT_ROOT / cfg["paths"]["silver"]["root"] / "eda_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )
    print(f"[OK] Resumen EDA guardado en: {summary_path}")

    # Generar figuras en alta resolución (300 DPI)
    fig_dir = PROJECT_ROOT / "reporte" / "figuras"
    fig_eurosat = fig_dir / "eda_eurosat_clases_rgb.png"
    fig_tlaxcala = fig_dir / "eda_tlaxcala_calibracion_rgb.png"

    plot_eurosat_eda(df_v_eda_clases, fig_eurosat)
    plot_tlaxcala_calibration_eda(df_tiles_rgb, df_tlaxcala_years, fig_tlaxcala)
    print(f"[OK] Figura generada (300 DPI): {fig_eurosat}")
    print(f"[OK] Figura generada (300 DPI): {fig_tlaxcala}")

    # Imprimir reporte resumido en consola
    ea = summary["eurosat_audit"]
    ed = summary["eurosat_md5_duplicates"]
    tp = summary["tlaxcala_pairing"]
    tb = summary["tlaxcala_spatial_extent"]

    print("\n" + "=" * 78)
    print("RESULTADOS DEL EDA EN GOOGLE BIGQUERY SANDBOX")
    print("=" * 78)
    print(
        f"EuroSAT : filas={int(ea['total_filas']):,} | válidas={int(ea['total_validas']):,} | "
        f"nulos={int(ea['filas_con_nulos'])} | MD5 únicos={int(ea['hashes_md5_unicos']):,} | "
        f"duplicados MD5={int(ea['filas_duplicadas_md5']):,} "
        f"(grupos={int(ed['grupos_md5_duplicados'])}, entre_clases={int(ed['grupos_entre_clases'])})"
    )
    print(
        f"Splits  : train={int(ea['n_train']):,} | val={int(ea['n_val']):,} | test={int(ea['n_test']):,}"
    )
    print("-" * 78)
    print(
        f"Tlaxcala: pares 1:1={int(tp['celdas_emparejadas_1a1']):,} celdas/año "
        f"(solo_2018={int(tp['solo_2018'])}, solo_2025={int(tp['solo_2025'])}) | "
        f"hectáreas={float(tp['hectareas_monitoreadas']):,.2f} ha"
    )
    for row in summary["tlaxcala_by_year"]:
        print(
            f"  - {int(row['capture_year'])} ({row['fecha_captura']}): "
            f"{int(row['total_celdas']):,} celdas | "
            f"valid_pct min/avg={float(row['min_valid_pixel_pct']):.2f}%/{float(row['avg_valid_pixel_pct']):.2f}% | "
            f"RGB=({float(row['mean_r']):.2f}, {float(row['mean_g']):.2f}, {float(row['mean_b']):.2f})"
        )
    print(
        f"BBox WGS84 (geom GEOGRAPHY): lon=[{float(tb['bbox_min_lon']):.6f}, {float(tb['bbox_max_lon']):.6f}], "
        f"lat=[{float(tb['bbox_min_lat']):.6f}, {float(tb['bbox_max_lat']):.6f}] | "
        f"extensión={float(tb['ancho_este_oeste_km']):.2f} km x {float(tb['alto_norte_sur_km']):.2f} km"
    )
    print("=" * 78 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
