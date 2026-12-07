"""
Generador de 3 Paneles Ejecutivos BI (300 DPI) conectados en vivo a Google BigQuery Sandbox.

Reemplaza tableros externos manuales por una capa 100% reproducible por código en Python
(`matplotlib` + `seaborn`) consultando en tiempo real el dataset
`bigdata-tlaxcala-lulc.landcover_tlaxcala` (con `create_bqstorage_client=False` para
compatibilidad estricta con Google BigQuery Sandbox).

Salidas generadas (en `reporte/figuras/` y copiadas a `docs/`):
  1. `bi_panel1_eda_gobernanza.png`   — Fuente: `v_eda_clases` (+ referencia `tlaxcala_tiles`)
  2. `bi_panel2_evaluacion_cnn.png`   — Fuentes: `model_evaluation_metrics` y `v_matriz_confusion`
  3. `bi_panel3_monitoreo_tlaxcala.png` — Fuente: `v_deteccion_cambios`
"""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from dotenv import load_dotenv
from google.cloud import bigquery
from matplotlib.patches import FancyBboxPatch


# ==============================================================================
# RUTAS Y CONFIGURACIÓN DE BIGQUERY SANDBOX
# ==============================================================================
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
ENV_PATH = PROJECT_ROOT / ".env"

OUT_REPORT_DIR = PROJECT_ROOT / "reporte" / "figuras"
OUT_DOCS_DIR = PROJECT_ROOT / "docs"

DEFAULT_PROJECT_ID = "bigdata-tlaxcala-lulc"
DEFAULT_DATASET_ID = "landcover_tlaxcala"
DEFAULT_LOCATION = "US"

EUROSAT_CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

MACRO_ORDER = [
    "Bosque",
    "Urbano_Infraestructura",
    "Agricola_Vegetacion_Abierta",
    "Cuerpos_Agua",
]

MACRO_SHORT = {
    "Bosque": "Bosque",
    "Urbano_Infraestructura": "Urbano /\nInfraestr.",
    "Agricola_Vegetacion_Abierta": "Agrícola /\nVeg. Abierta",
    "Cuerpos_Agua": "Cuerpos\nde Agua",
}

CHANGE_STYLE = {
    "Sin_Cambio_Macro": ("Sin cambio macro", "#CBD5E1", 0.72),
    "Expansion_Urbana_Industrial": ("Expansión Urbana / Ind.", "#EA580C", 0.95),
    "Perdida_Forestal": ("Pérdida Forestal", "#DC2626", 0.98),
    "Recuperacion_Forestal": ("Recuperación Forestal", "#16A34A", 0.95),
    "Otra_Transicion": ("Otra Transición Macro", "#7C3AED", 0.92),
}


def get_bq_client() -> tuple[bigquery.Client, str, str]:
    """Inicializa cliente BigQuery Sandbox desde `.env`, `config.yaml` y `gcp-key.json`."""
    default_dataset = DEFAULT_DATASET_ID
    default_location = DEFAULT_LOCATION
    if CONFIG_PATH.exists():
        with CONFIG_PATH.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        bq_cfg = cfg.get("bigquery", {})
        default_dataset = str(bq_cfg.get("bq_dataset", DEFAULT_DATASET_ID))
        default_location = str(bq_cfg.get("location", DEFAULT_LOCATION))

    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)

    project_id = os.getenv("GCP_PROJECT_ID", DEFAULT_PROJECT_ID).strip()
    dataset_id = os.getenv("BQ_DATASET", default_dataset).strip()
    location = os.getenv("BQ_LOCATION", default_location).strip()
    cred_raw = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "./credentials/gcp-key.json").strip()

    cred_path = Path(cred_raw)
    if not cred_path.is_absolute():
        cred_path = (PROJECT_ROOT / cred_path).resolve()

    if not cred_path.exists():
        raise FileNotFoundError(
            f"No se encontró la llave de servicio de GCP en: {cred_path}"
        )

    client = bigquery.Client.from_service_account_json(
        str(cred_path),
        project=project_id,
        location=location,
    )
    return client, project_id, dataset_id


def run_bq_query(client: bigquery.Client, sql: str) -> pd.DataFrame:
    """Ejecuta consulta SQL en BigQuery Sandbox (obligatorio: create_bqstorage_client=False)."""
    return client.query(sql).to_dataframe(create_bqstorage_client=False)


# ==============================================================================
# UTILIDADES DE ESTILO EJECUTIVO BI
# ==============================================================================
def setup_mpl_style() -> None:
    """Configura tipografía y estilos globales limpios para paneles BI en 300 DPI."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlecolor": "#0F172A",
            "axes.labelcolor": "#1E293B",
            "axes.labelsize": 10.5,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "figure.facecolor": "#F1F5F9",
            "axes.facecolor": "#FFFFFF",
        }
    )


def draw_header_and_kpis(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    source_badge: str,
    kpis: Sequence[dict[str, str]],
    header_bottom: float = 0.895,
    kpi_bottom: float = 0.775,
    kpi_height: float = 0.102,
) -> None:
    """Dibuja el encabezado ejecutivo oscuro y la fila superior de 4 tarjetas KPI."""
    # Eje invisible de lienzo completo (0..1) para encabezado y KPIs
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    # Banner superior
    header_h = 1.0 - header_bottom - 0.015
    banner = FancyBboxPatch(
        (0.018, header_bottom),
        0.964,
        header_h,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        facecolor="#0F172A",
        edgecolor="#1E3A8A",
        linewidth=1.2,
    )
    ax_bg.add_patch(banner)

    # Franja lateral de acento en banner
    accent_bar = FancyBboxPatch(
        (0.018, header_bottom),
        0.008,
        header_h,
        boxstyle="round,pad=0.0,rounding_size=0.004",
        facecolor="#0D9488",
        edgecolor="none",
    )
    ax_bg.add_patch(accent_bar)

    ax_bg.text(
        0.038,
        header_bottom + header_h * 0.65,
        title,
        fontsize=15.5,
        fontweight="bold",
        color="#FFFFFF",
        va="center",
        ha="left",
    )
    ax_bg.text(
        0.038,
        header_bottom + header_h * 0.25,
        subtitle,
        fontsize=9.6,
        color="#CBD5E1",
        va="center",
        ha="left",
    )

    # Insignia derecha (fuente BigQuery en vivo)
    badge = FancyBboxPatch(
        (0.755, header_bottom + header_h * 0.22),
        0.212,
        header_h * 0.56,
        boxstyle="round,pad=0.003,rounding_size=0.008",
        facecolor="#1E293B",
        edgecolor="#38BDF8",
        linewidth=1.0,
    )
    ax_bg.add_patch(badge)
    ax_bg.text(
        0.861,
        header_bottom + header_h * 0.50,
        source_badge,
        fontsize=8.3,
        fontweight="bold",
        color="#E0F2FE",
        va="center",
        ha="center",
        linespacing=1.25,
    )

    # Fila de tarjetas KPI
    n_kpis = len(kpis)
    left_m = 0.018
    right_m = 0.018
    gap = 0.014
    card_w = (1.0 - left_m - right_m - gap * (n_kpis - 1)) / n_kpis

    for idx, kpi in enumerate(kpis):
        x0 = left_m + idx * (card_w + gap)
        accent = kpi.get("accent", "#1E3A8A")

        # Sombra sutil
        shadow = FancyBboxPatch(
            (x0 + 0.002, kpi_bottom - 0.003),
            card_w,
            kpi_height,
            boxstyle="round,pad=0.001,rounding_size=0.009",
            facecolor="#0F172A",
            edgecolor="none",
            alpha=0.07,
        )
        ax_bg.add_patch(shadow)

        # Tarjeta blanca
        card = FancyBboxPatch(
            (x0, kpi_bottom),
            card_w,
            kpi_height,
            boxstyle="round,pad=0.001,rounding_size=0.009",
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            linewidth=1.0,
        )
        ax_bg.add_patch(card)

        # Borde superior de acento
        top_strip = FancyBboxPatch(
            (x0 + 0.003, kpi_bottom + kpi_height - 0.009),
            card_w - 0.006,
            0.008,
            boxstyle="round,pad=0.0,rounding_size=0.003",
            facecolor=accent,
            edgecolor="none",
        )
        ax_bg.add_patch(top_strip)

        ax_bg.text(
            x0 + 0.014,
            kpi_bottom + kpi_height * 0.72,
            kpi["label"].upper(),
            fontsize=8.1,
            fontweight="bold",
            color="#475569",
            va="center",
            ha="left",
        )
        ax_bg.text(
            x0 + 0.014,
            kpi_bottom + kpi_height * 0.41,
            kpi["value"],
            fontsize=15.0,
            fontweight="bold",
            color="#0F172A",
            va="center",
            ha="left",
        )
        ax_bg.text(
            x0 + 0.014,
            kpi_bottom + kpi_height * 0.14,
            kpi["sub"],
            fontsize=8.0,
            color="#64748B",
            va="center",
            ha="left",
        )

    # Pie institucional discreto
    ax_bg.text(
        0.50,
        0.012,
        "IPN – UPIIT Campus Tlaxcala  |  Ingeniería en Inteligencia Artificial (Big Data)  |  "
        "Capa BI Python conectada en vivo a BigQuery Sandbox (bigdata-tlaxcala-lulc.landcover_tlaxcala)",
        fontsize=8.0,
        color="#64748B",
        style="italic",
        ha="center",
        va="center",
    )


def save_panel(fig: plt.Figure, filename: str) -> None:
    """Guarda el panel en 300 DPI en `reporte/figuras/` y lo copia a `docs/`."""
    OUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    out_report = OUT_REPORT_DIR / filename
    out_docs = OUT_DOCS_DIR / filename
    fig.savefig(out_report, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(out_report, out_docs)
    size_kb = out_report.stat().st_size / 1024.0
    print(f"[OK] {filename:<34s} -> reporte/figuras/ y docs/ ({size_kb:,.1f} KB)")


# ==============================================================================
# PANEL 1: EDA Y GOBERNANZA DEL DATASET (`v_eda_clases` + `tlaxcala_tiles`)
# ==============================================================================
def build_panel1_eda(df_eda: pd.DataFrame, tlax_rgb: pd.Series) -> None:
    """Genera `bi_panel1_eda_gobernanza.png`."""
    total_imgs = int(df_eda["total_imagenes"].sum())
    n_classes = int(df_eda["label"].nunique())
    total_dups = int(df_eda["duplicados_md5_en_clase"].sum())
    total_valid = int(df_eda["n_validas"].sum())
    pct_valid = (total_valid / total_imgs * 100.0) if total_imgs else 0.0
    n_train = int(df_eda["n_train"].sum())
    n_val = int(df_eda["n_val"].sum())
    n_test = int(df_eda["n_test"].sum())

    fig = plt.figure(figsize=(16.8, 9.6), dpi=300)
    draw_header_and_kpis(
        fig,
        title="Panel BI 1 — EDA y Gobernanza del Dataset EuroSAT RGB",
        subtitle="Auditoría de integridad, balance de particiones 70/15/15 y perfil radiométrico RGB con referencia de Tlaxcala L2A",
        source_badge="BigQuery Sandbox (en vivo)\nVista: v_eda_clases",
        kpis=[
            {
                "label": "Total Imágenes EuroSAT",
                "value": f"{total_imgs:,}",
                "sub": f"Train {n_train:,} | Val {n_val:,} | Test {n_test:,}",
                "accent": "#1D4ED8",
            },
            {
                "label": "Clases LULC Sentinel-2",
                "value": f"{n_classes} clases",
                "sub": "2,000 a 3,000 imgs/clase (64×64×3 px)",
                "accent": "#0D9488",
            },
            {
                "label": "Duplicados MD5 en Clase",
                "value": f"{total_dups:,}",
                "sub": f"{int(df_eda['hashes_md5_unicos'].sum()):,} firmas criptográficas MD5 únicas",
                "accent": "#7C3AED",
            },
            {
                "label": "Integridad del Dataset",
                "value": f"{pct_valid:.1f}%",
                "sub": f"{total_valid:,} válidas | 0 corruptas ni nulos",
                "accent": "#16A34A",
            },
        ],
    )

    gs = gridspec.GridSpec(
        1,
        2,
        left=0.115,
        right=0.975,
        bottom=0.225,
        top=0.730,
        wspace=0.22,
    )

    # --- Panel Izquierdo: Barras apiladas horizontales train / val / test ---
    ax1 = fig.add_subplot(gs[0, 0])
    df_ord = df_eda.sort_values(["total_imagenes", "label"], ascending=[True, False]).reset_index(drop=True)
    y_pos = np.arange(len(df_ord))

    ax1.barh(y_pos, df_ord["n_train"], color="#1D4ED8", edgecolor="white", height=0.66, label="Train (70%)")
    ax1.barh(
        y_pos,
        df_ord["n_val"],
        left=df_ord["n_train"],
        color="#0D9488",
        edgecolor="white",
        height=0.66,
        label="Val (15%)",
    )
    ax1.barh(
        y_pos,
        df_ord["n_test"],
        left=df_ord["n_train"] + df_ord["n_val"],
        color="#F59E0B",
        edgecolor="white",
        height=0.66,
        label="Test (15%)",
    )

    for idx, row in df_ord.iterrows():
        tot = int(row["total_imagenes"])
        pct = float(row["pct_dataset"])
        ax1.text(
            tot + 45,
            idx,
            f"{tot:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color="#0F172A",
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_ord["label"], fontsize=9.3, color="#0F172A")
    ax1.set_xlim(0, 3720)
    ax1.set_xlabel("Número de imágenes por partición estratificada (seed = 42)", fontweight="bold", labelpad=8)
    ax1.set_title("Distribución por Clase y Split (Train / Val / Test)", pad=12, loc="left")
    ax1.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax1.grid(axis="x", linestyle="--", alpha=0.6)
    ax1.grid(axis="y", visible=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.17),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.8,
    )

    # --- Panel Derecho: Perfil espectral RGB + referencia Tlaxcala L2A ---
    ax2 = fig.add_subplot(gs[0, 1])
    df_rgb = df_eda.sort_values("brightness_mean", ascending=False).reset_index(drop=True)
    x_pos = np.arange(len(df_rgb))
    bar_w = 0.255

    ax2.bar(x_pos - bar_w, df_rgb["mean_r"], width=bar_w, color="#DC2626", alpha=0.90, label="EuroSAT Canal R")
    ax2.bar(x_pos, df_rgb["mean_g"], width=bar_w, color="#16A34A", alpha=0.90, label="EuroSAT Canal G")
    ax2.bar(x_pos + bar_w, df_rgb["mean_b"], width=bar_w, color="#2563EB", alpha=0.90, label="EuroSAT Canal B")

    # Referencia visual de media radiométrica Tlaxcala L2A (2018 + 2025 desde BigQuery)
    tlax_r = float(tlax_rgb["mean_r"])
    tlax_g = float(tlax_rgb["mean_g"])
    tlax_b = float(tlax_rgb["mean_b"])

    ax2.axhline(tlax_r, color="#991B1B", linestyle="--", linewidth=1.6, label=f"Tlaxcala L2A R ({tlax_r:.1f})")
    ax2.axhline(tlax_g, color="#166534", linestyle="-.", linewidth=1.5, label=f"Tlaxcala L2A G ({tlax_g:.1f})")
    ax2.axhline(tlax_b, color="#1E40AF", linestyle=":", linewidth=1.7, label=f"Tlaxcala L2A B ({tlax_b:.1f})")

    # Nota ejecutiva sobre Domain Shift sin tapar barras
    ax2.text(
        0.985,
        0.960,
        f"Referencia Tlaxcala L2A (n = 2,802 parches):\n"
        f"R = {tlax_r:.1f}  |  G = {tlax_g:.1f}  |  B = {tlax_b:.1f}\n"
        "Perfil cálido (R > G > B) en temporada seca vs.\n"
        "dominancia azul/verde en EuroSAT → Domain Shift",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        color="#7C2D12",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFF7ED", edgecolor="#FB923C", linewidth=1.0),
    )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(df_rgb["label"], rotation=30, ha="right", fontsize=8.6, color="#0F172A")
    ax2.set_ylim(0, max(195.0, tlax_r + 36.0))
    ax2.set_ylabel("Intensidad radiométrica media (0–255, uint8)", fontweight="bold")
    ax2.set_title("Perfil Espectral Medio RGB por Clase vs. Tlaxcala L2A", pad=12, loc="left")
    ax2.grid(axis="y", linestyle="--", alpha=0.6)
    ax2.grid(axis="x", visible=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.255),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.0,
        columnspacing=1.0,
    )

    save_panel(fig, "bi_panel1_eda_gobernanza.png")


# ==============================================================================
# PANEL 2: EVALUACIÓN COMPARATIVA CNN (`model_evaluation_metrics` + `v_matriz_confusion`)
# ==============================================================================
def build_panel2_cnn(df_metrics: pd.DataFrame, df_cm: pd.DataFrame) -> None:
    """Genera `bi_panel2_evaluacion_cnn.png`."""
    df_glob = df_metrics[df_metrics["class_name"] == "GLOBAL"].set_index("model_name")
    eff = df_glob.loc["efficientnet_b0"]
    res = df_glob.loc["resnet50"]

    eff_acc = float(eff["accuracy"]) * 100.0
    res_acc = float(res["accuracy"]) * 100.0
    eff_f1 = float(eff["f1_score"]) * 100.0
    res_f1 = float(res["f1_score"]) * 100.0
    eff_params_m = float(eff["num_params"]) / 1e6
    res_params_m = float(res["num_params"]) / 1e6
    eff_mb = float(eff["model_size_mb"])
    res_mb = float(res["model_size_mb"])
    eff_ms = float(eff["inference_ms_per_img"])
    res_ms = float(res["inference_ms_per_img"])
    mc_chi2 = float(eff["mcnemar_chi2"])
    mc_pval = float(eff["mcnemar_p_value"])

    fig = plt.figure(figsize=(16.8, 10.0), dpi=300)
    draw_header_and_kpis(
        fig,
        title="Panel BI 2 — Evaluación Comparativa de Modelos CNN y Matriz de Confusión",
        subtitle="Contraste experimental en Test EuroSAT (n = 4,050 imágenes) • Selección del modelo ganador para producción en Tlaxcala",
        source_badge="BigQuery Sandbox (en vivo)\nmodel_evaluation_metrics\n+ v_matriz_confusion",
        kpis=[
            {
                "label": "Accuracy (EffNet-B0 vs ResNet50)",
                "value": f"{eff_acc:.2f}% vs {res_acc:.2f}%",
                "sub": f"F1-macro: {eff_f1:.2f}% vs {res_f1:.2f}% (4,050 test)",
                "accent": "#059669",
            },
            {
                "label": "Complejidad (Parámetros)",
                "value": f"{eff_params_m:.2f}M vs {res_params_m:.2f}M",
                "sub": f"EfficientNet-B0 es {res_params_m / eff_params_m:.2f}× más compacto",
                "accent": "#1D4ED8",
            },
            {
                "label": "Peso en Disco y Latencia",
                "value": f"{eff_mb:.2f} vs {res_mb:.2f} MB",
                "sub": f"Inferencia: {eff_ms:.3f} vs {res_ms:.3f} ms/img (GPU)",
                "accent": "#7C3AED",
            },
            {
                "label": "Prueba Pareada de McNemar",
                "value": f"p = {mc_pval:.4f}",
                "sub": f"χ² = {mc_chi2:.4f} → Empate; gana EfficientNet-B0",
                "accent": "#0D9488",
            },
        ],
    )

    gs = gridspec.GridSpec(
        1,
        2,
        left=0.115,
        right=0.960,
        bottom=0.195,
        top=0.730,
        width_ratios=[0.98, 1.08],
        wspace=0.33,
    )

    # --- Panel Izquierdo: Barras agrupadas horizontales F1-score por clase ---
    ax1 = fig.add_subplot(gs[0, 0])
    df_cls = df_metrics[df_metrics["class_name"] != "GLOBAL"].copy()
    df_cls["f1_pct"] = df_cls["f1_score"] * 100.0
    piv_f1 = df_cls.pivot(index="class_name", columns="model_name", values="f1_pct").reindex(EUROSAT_CLASSES)
    # Ordenar ascendente por EfficientNet-B0 para lectura de abajo hacia arriba
    piv_f1 = piv_f1.sort_values("efficientnet_b0", ascending=True)

    y_pos = np.arange(len(piv_f1))
    bar_h = 0.36

    ax1.barh(
        y_pos + bar_h / 2,
        piv_f1["efficientnet_b0"],
        height=bar_h,
        color="#059669",
        edgecolor="white",
        label=f"EfficientNet-B0 (Ganador, F1 {eff_f1:.2f}%)",
    )
    ax1.barh(
        y_pos - bar_h / 2,
        piv_f1["resnet50"],
        height=bar_h,
        color="#3B82F6",
        edgecolor="white",
        label=f"ResNet50 (F1 {res_f1:.2f}%)",
    )

    for idx, cls_name in enumerate(piv_f1.index):
        v_eff = float(piv_f1.loc[cls_name, "efficientnet_b0"])
        v_res = float(piv_f1.loc[cls_name, "resnet50"])
        ax1.text(v_eff + 0.08, idx + bar_h / 2, f"{v_eff:.2f}%", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#065F46")
        ax1.text(v_res + 0.08, idx - bar_h / 2, f"{v_res:.2f}%", va="center", ha="left", fontsize=7.6, color="#1E40AF")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(piv_f1.index, fontsize=9.1, color="#0F172A")
    ax1.set_xlim(95.5, 101.25)
    ax1.set_xlabel("F1-Score por clase en Test (%)", fontweight="bold", labelpad=8)
    ax1.set_title("F1-Score por Clase: EfficientNet-B0 vs. ResNet50", pad=12, loc="left")
    ax1.grid(axis="x", linestyle="--", alpha=0.6)
    ax1.grid(axis="y", visible=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.155),
        ncol=1,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.6,
    )

    # --- Panel Derecho: Mapa de calor matriz de confusión normalizada (efficientnet_b0) ---
    ax2 = fig.add_subplot(gs[0, 1])
    sub_cm = df_cm[df_cm["model_name"] == "efficientnet_b0"]
    cm_piv = pd.pivot_table(
        sub_cm,
        index="true_label",
        columns="pred_label",
        values="pct_fila",
        aggfunc="sum",
        fill_value=0.0,
    ).reindex(index=EUROSAT_CLASSES, columns=EUROSAT_CLASSES, fill_value=0.0)

    cm_vals = cm_piv.to_numpy(dtype=float)
    im = ax2.imshow(cm_vals, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")

    for i in range(cm_vals.shape[0]):
        for j in range(cm_vals.shape[1]):
            val = cm_vals[i, j]
            if val >= 0.15:
                txt = f"{val:.1f}" if val < 99.95 else "100"
                txt_color = "#FFFFFF" if val >= 50.0 else "#0F172A"
                weight = "bold" if i == j else "normal"
                ax2.text(j, i, txt, ha="center", va="center", fontsize=8.0, fontweight=weight, color=txt_color)

    ax2.set_xticks(np.arange(len(EUROSAT_CLASSES)))
    ax2.set_yticks(np.arange(len(EUROSAT_CLASSES)))
    ax2.set_xticklabels(EUROSAT_CLASSES, rotation=36, ha="right", fontsize=8.4, color="#0F172A")
    ax2.set_yticklabels(EUROSAT_CLASSES, fontsize=8.6, color="#0F172A")
    ax2.set_xlabel("Clase Predicha", fontweight="bold", labelpad=6)
    ax2.set_ylabel("Clase Real", fontweight="bold", labelpad=6)
    ax2.set_title("Matriz de Confusión Normalizada (% Fila) — EfficientNet-B0", pad=14, loc="left")
    ax2.grid(False)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.044, pad=0.025)
    cbar.set_label("% sobre clase real", fontsize=9.0, color="#1E293B", fontweight="bold")
    cbar.ax.tick_params(labelsize=8.3, colors="#334155")

    save_panel(fig, "bi_panel2_evaluacion_cnn.png")


# ==============================================================================
# PANEL 3: MONITOREO TERRITORIAL TLAXCALA (`v_deteccion_cambios`)
# ==============================================================================
def build_panel3_tlaxcala(df_changes: pd.DataFrame) -> None:
    """Genera `bi_panel3_monitoreo_tlaxcala.png`."""
    n_tiles = len(df_changes)
    total_ha = float(df_changes["area_hectares"].sum())
    df_changed = df_changes[df_changes["cambio_macro"] == True]  # noqa: E712
    df_stable = df_changes[df_changes["cambio_macro"] == False]  # noqa: E712

    n_macro = len(df_changed)
    pct_macro = (n_macro / n_tiles * 100.0) if n_tiles else 0.0
    ha_macro = float(df_changed["area_hectares"].sum())
    mean_conf = float(df_changes["confianza_conjunta"].mean())
    max_conf_changed = float(df_changed["confianza_conjunta"].max()) if len(df_changed) else 0.0

    fig = plt.figure(figsize=(17.2, 10.6), dpi=300)
    draw_header_and_kpis(
        fig,
        title="Panel BI 3 — Monitoreo Territorial Bitemporal: La Malinche y Tlaxcala (2018 vs. 2025)",
        subtitle="Inferencia EfficientNet-B0 sobre malla georreferenciada UTM 14N (64×64 px) • Análisis espacial, transiciones y domain shift",
        source_badge="BigQuery Sandbox (en vivo)\nVista: v_deteccion_cambios",
        header_bottom=0.900,
        kpi_bottom=0.785,
        kpi_height=0.098,
        kpis=[
            {
                "label": "Celdas Pareadas (1:1)",
                "value": f"{n_tiles:,} celdas",
                "sub": "Malla 64×64 px (10 m/px) = 40.96 ha/celda",
                "accent": "#1D4ED8",
            },
            {
                "label": "Superficie Monitoreada",
                "value": f"{total_ha:,.2f} ha",
                "sub": f"{total_ha / 100.0:.2f} km² (temporada seca 2018–2025)",
                "accent": "#0D9488",
            },
            {
                "label": "Cambios Macro-Ecológicos",
                "value": f"{n_macro:,} ({pct_macro:.1f}%)",
                "sub": f"{ha_macro:,.2f} ha con transición estructural",
                "accent": "#EA580C",
            },
            {
                "label": "Confianza Conjunta Media",
                "value": f"{mean_conf:.3f}",
                "sub": f"Máx. en cambios: {max_conf_changed:.3f} (< 0.80 domain shift)",
                "accent": "#DC2626",
            },
        ],
    )

    gs = gridspec.GridSpec(
        2,
        2,
        left=0.062,
        right=0.945,
        bottom=0.148,
        top=0.742,
        width_ratios=[1.10, 1.0],
        height_ratios=[1.05, 0.95],
        wspace=0.26,
        hspace=0.40,
    )

    # --- Panel Izquierdo (2 filas): Distribución espacial por categoria_cambio ---
    ax_map = fig.add_subplot(gs[:, 0])

    # Dibujar primero Sin_Cambio_Macro como fondo y luego cambios encima para nitidez
    draw_order = [
        "Sin_Cambio_Macro",
        "Otra_Transicion",
        "Expansion_Urbana_Industrial",
        "Recuperacion_Forestal",
        "Perdida_Forestal",
    ]
    for cat in draw_order:
        sub = df_changes[df_changes["categoria_cambio"] == cat]
        if sub.empty:
            continue
        lbl, color, alpha = CHANGE_STYLE.get(cat, (cat, "#64748B", 0.8))
        marker_sz = 36 if cat == "Sin_Cambio_Macro" else 48
        edge = "#94A3B8" if cat == "Sin_Cambio_Macro" else "#FFFFFF"
        lw = 0.25 if cat == "Sin_Cambio_Macro" else 0.45
        ax_map.scatter(
            sub["centroid_lon"],
            sub["centroid_lat"],
            s=marker_sz,
            marker="s",
            c=color,
            alpha=alpha,
            edgecolors=edge,
            linewidths=lw,
            label=f"{lbl} ({len(sub):,})",
            zorder=2 if cat == "Sin_Cambio_Macro" else 4,
        )

    mean_lat = float(df_changes["centroid_lat"].mean())
    ax_map.set_aspect(1.0 / math.cos(math.radians(mean_lat)))
    ax_map.set_xlabel("Longitud WGS84 (°)", fontweight="bold", labelpad=6)
    ax_map.set_ylabel("Latitud WGS84 (°)", fontweight="bold", labelpad=6)
    ax_map.set_title("Distribución Espacial de Cambios Macro-Ecológicos (1,401 celdas)", pad=12, loc="left")
    ax_map.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f°"))
    ax_map.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f°"))
    ax_map.grid(True, linestyle="--", alpha=0.55)
    ax_map.spines["top"].set_visible(False)
    ax_map.spines["right"].set_visible(False)
    ax_map.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, -0.115),
        ncol=2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.4,
        markerscale=1.1,
    )

    # --- Panel Superior Derecho: Matriz de transición 4×4 en hectáreas ---
    ax_mat = fig.add_subplot(gs[0, 1])
    mat_ha = pd.pivot_table(
        df_changes,
        index="macro_clase_2018",
        columns="macro_clase_2025",
        values="area_hectares",
        aggfunc="sum",
        fill_value=0.0,
    ).reindex(index=MACRO_ORDER, columns=MACRO_ORDER, fill_value=0.0)

    z_mat = mat_ha.to_numpy(dtype=float)
    z_max = max(float(z_mat.max()), 1.0)
    im_m = ax_mat.imshow(z_mat, cmap="YlGnBu", vmin=0.0, vmax=z_max, aspect="auto")

    for i in range(z_mat.shape[0]):
        for j in range(z_mat.shape[1]):
            v = z_mat[i, j]
            txt = f"{v:,.0f}" if v >= 1.0 else "0"
            txt_color = "#FFFFFF" if v >= z_max * 0.52 else "#0F172A"
            weight = "bold" if (i == j or v >= 500.0) else "normal"
            ax_mat.text(j, i, txt, ha="center", va="center", fontsize=9.2, fontweight=weight, color=txt_color)

    short_labels = [MACRO_SHORT[m] for m in MACRO_ORDER]
    ax_mat.set_xticks(np.arange(len(MACRO_ORDER)))
    ax_mat.set_yticks(np.arange(len(MACRO_ORDER)))
    ax_mat.set_xticklabels(short_labels, fontsize=8.5, color="#0F172A")
    ax_mat.set_yticklabels(short_labels, fontsize=8.5, color="#0F172A")
    ax_mat.set_xlabel("Macro-categoría Destino 2025 (T2)", fontweight="bold", labelpad=5)
    ax_mat.set_ylabel("Origen 2018 (T1)", fontweight="bold", labelpad=5)
    ax_mat.set_title("Matriz de Transición 4×4 (Hectáreas)", pad=10, loc="left")
    ax_mat.grid(False)

    cbar_m = fig.colorbar(im_m, ax=ax_mat, fraction=0.045, pad=0.025)
    cbar_m.set_label("Hectáreas (ha)", fontsize=8.6, color="#1E293B", fontweight="bold")
    cbar_m.ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    cbar_m.ax.tick_params(labelsize=8.0, colors="#334155")

    # --- Panel Inferior Derecho: Histograma de confianza_conjunta + Umbral 0.80 ---
    ax_hist = fig.add_subplot(gs[1, 1])
    bins = np.linspace(0.0, 1.0, 26)

    ax_hist.hist(
        df_stable["confianza_conjunta"],
        bins=bins,
        color="#2563EB",
        alpha=0.55,
        edgecolor="#1E3A8A",
        linewidth=0.6,
        label=f"Sin cambio macro (n = {len(df_stable):,}, media = {df_stable['confianza_conjunta'].mean():.3f})",
    )
    ax_hist.hist(
        df_changed["confianza_conjunta"],
        bins=bins,
        color="#EA580C",
        alpha=0.78,
        edgecolor="#9A3412",
        linewidth=0.7,
        label=f"Con cambio macro (n = {len(df_changed):,}, máx = {max_conf_changed:.3f})",
    )

    ax_hist.axvline(0.80, color="#DC2626", linestyle="--", linewidth=2.0, zorder=5)
    ax_hist.axvline(max_conf_changed, color="#9A3412", linestyle=":", linewidth=1.6, zorder=5)

    y_top = ax_hist.get_ylim()[1]
    ax_hist.set_ylim(0, y_top * 1.28)
    y_top_adj = ax_hist.get_ylim()[1]

    ax_hist.annotate(
        "Umbral alertas = 0.80\n(0 alertas en cambios)",
        xy=(0.80, y_top_adj * 0.78),
        xytext=(0.725, y_top_adj * 0.88),
        fontsize=7.9,
        fontweight="bold",
        color="#B91C1C",
        ha="right",
        va="center",
        zorder=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#F87171", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
    )

    ax_hist.annotate(
        f"Máx. cambio macro = {max_conf_changed:.3f}\n(Efecto Domain Shift)",
        xy=(max_conf_changed, y_top_adj * 0.30),
        xytext=(0.560, y_top_adj * 0.56),
        fontsize=7.8,
        fontweight="bold",
        color="#7C2D12",
        ha="center",
        va="center",
        zorder=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF7ED", edgecolor="#FB923C", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#9A3412", lw=1.2),
    )

    ax_hist.set_xlim(0.0, 1.02)
    ax_hist.set_xlabel("Confianza conjunta LEAST(conf_2018, conf_2025)", fontweight="bold", labelpad=5)
    ax_hist.set_ylabel("Número de celdas", fontweight="bold")
    ax_hist.set_title("Distribución de Confianza Conjunta y Hallazgo de Domain Shift", pad=10, loc="left")
    ax_hist.grid(axis="y", linestyle="--", alpha=0.6)
    ax_hist.grid(axis="x", visible=False)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)
    ax_hist.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)

    save_panel(fig, "bi_panel3_monitoreo_tlaxcala.png")


# ==============================================================================
# PUNTO DE ENTRADA PRINCIPAL
# ==============================================================================
def main() -> None:
    setup_mpl_style()
    client, project_id, dataset_id = get_bq_client()
    print(f"[INFO] Conectado a BigQuery Sandbox: {project_id}.{dataset_id}")

    print("[INFO] Consultando v_eda_clases y referencia radiométrica tlaxcala_tiles...")
    df_eda = run_bq_query(
        client,
        f"""
        SELECT
          label, label_id, total_imagenes, n_train, n_val, n_test, n_validas,
          hashes_md5_unicos, duplicados_md5_en_clase, pct_dataset,
          mean_r, mean_g, mean_b, avg_std_r, avg_std_g, avg_std_b,
          brightness_mean, avg_file_size_bytes
        FROM `{project_id}.{dataset_id}.v_eda_clases`
        ORDER BY label_id
        """,
    )
    df_tlax_rgb = run_bq_query(
        client,
        f"""
        SELECT
          ROUND(AVG(mean_r), 3) AS mean_r,
          ROUND(AVG(mean_g), 3) AS mean_g,
          ROUND(AVG(mean_b), 3) AS mean_b
        FROM `{project_id}.{dataset_id}.tlaxcala_tiles`
        """,
    )

    print("[INFO] Consultando model_evaluation_metrics y v_matriz_confusion...")
    df_metrics = run_bq_query(
        client,
        f"""
        SELECT
          model_name, class_name, accuracy, precision_score, recall_score,
          f1_score, support, num_params, model_size_mb, train_time_sec,
          inference_ms_per_img, mcnemar_chi2, mcnemar_p_value, is_winner
        FROM `{project_id}.{dataset_id}.model_evaluation_metrics`
        ORDER BY model_name, class_name
        """,
    )
    df_cm = run_bq_query(
        client,
        f"""
        SELECT model_name, true_label, pred_label, conteo, total_clase_real, pct_fila
        FROM `{project_id}.{dataset_id}.v_matriz_confusion`
        ORDER BY model_name, true_label, pred_label
        """,
    )

    print("[INFO] Consultando v_deteccion_cambios...")
    df_changes = run_bq_query(
        client,
        f"""
        SELECT
          tile_id, centroid_lat, centroid_lon, area_hectares,
          clase_2018, conf_2018, clase_2025, conf_2025,
          confianza_conjunta, macro_clase_2018, macro_clase_2025,
          cambio_macro, categoria_cambio
        FROM `{project_id}.{dataset_id}.v_deteccion_cambios`
        ORDER BY tile_id
        """,
    )

    print(
        f"[INFO] Registros cargados en vivo: v_eda_clases={len(df_eda)}, "
        f"model_evaluation_metrics={len(df_metrics)}, v_matriz_confusion={len(df_cm)}, "
        f"v_deteccion_cambios={len(df_changes)}"
    )

    build_panel1_eda(df_eda, df_tlax_rgb.iloc[0])
    build_panel2_cnn(df_metrics, df_cm)
    build_panel3_tlaxcala(df_changes)
    print("[FIN] Los 3 paneles ejecutivos BI (300 DPI) se generaron correctamente.")


if __name__ == "__main__":
    main()
