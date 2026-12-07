"""
Generador del Diagrama Formal de Arquitectura del Sistema (300 DPI).

Crea una visualización limpia y moderna de la Arquitectura Medallón (Bronze -> Silver ->
Data Warehouse -> Deep Learning GPU -> Gold & Visualización BI y Geoespacial Unificada
en Python) implementada en el proyecto de Monitoreo Bitemporal LULC en Tlaxcala (2018 vs. 2025).

Salidas:
  - docs/arquitectura_pipeline.png
  - reporte/figuras/arquitectura_pipeline.png
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DOCS = PROJECT_ROOT / "docs" / "arquitectura_pipeline.png"
OUT_REPORT = PROJECT_ROOT / "reporte" / "figuras" / "arquitectura_pipeline.png"


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body_lines: list[str],
    facecolor: str,
    edgecolor: str,
    title_color: str = "#0F172A",
    body_color: str = "#1E293B",
    header_fill: str | None = None,
    title_size: float = 9.5,
    body_size: float = 8.1,
    linewidth: float = 1.6,
    rounding: float = 0.014,
) -> None:
    """Dibuja una tarjeta moderna con sombra sutil, encabezado opcional y texto centrado/alineado."""
    # Sombra suave
    shadow = FancyBboxPatch(
        (x + 0.004, y - 0.005),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={rounding}",
        facecolor="#0F172A",
        edgecolor="none",
        alpha=0.08,
        zorder=2,
    )
    ax.add_patch(shadow)

    # Caja principal
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=3,
    )
    ax.add_patch(card)

    if header_fill:
        hdr_h = min(0.036, h * 0.34)
        header = FancyBboxPatch(
            (x, y + h - hdr_h),
            w,
            hdr_h,
            boxstyle=f"round,pad=0.004,rounding_size={rounding}",
            facecolor=header_fill,
            edgecolor=edgecolor,
            linewidth=linewidth * 0.8,
            zorder=4,
        )
        ax.add_patch(header)
        ax.text(
            x + w / 2,
            y + h - hdr_h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color="white",
            zorder=5,
        )
        body_y = y + (h - hdr_h) / 2
    else:
        ax.text(
            x + w / 2,
            y + h - 0.018,
            title,
            ha="center",
            va="top",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=5,
        )
        body_y = y + (h - 0.032) / 2

    if body_lines:
        ax.text(
            x + w / 2,
            body_y,
            "\n".join(body_lines),
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            linespacing=1.35,
            zorder=5,
        )


def draw_layer_band(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    badge_text: str,
    band_bg: str,
    band_border: str,
    badge_bg: str,
) -> None:
    """Dibuja una banda horizontal de capa arquitectónica con etiqueta lateral izquierda."""
    band = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        facecolor=band_bg,
        edgecolor=band_border,
        linewidth=1.3,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(band)

    # Etiqueta vertical/pill a la izquierda
    badge_w = 0.092
    badge = FancyBboxPatch(
        (x + 0.008, y + 0.010),
        badge_w,
        h - 0.020,
        boxstyle="round,pad=0.003,rounding_size=0.010",
        facecolor=badge_bg,
        edgecolor="none",
        zorder=2,
    )
    ax.add_patch(badge)
    ax.text(
        x + 0.008 + badge_w / 2,
        y + h / 2,
        badge_text,
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="white",
        linespacing=1.25,
        zorder=3,
    )


def draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#334155",
    label: str | None = None,
    label_pos: tuple[float, float] | None = None,
    rad: float = 0.0,
    lw: float = 1.9,
) -> None:
    """Dibuja una flecha estilizada con etiqueta opcional en cápsula."""
    arrow = FancyArrowPatch(
        start,
        end,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=7.5,head_width=4.5",
        color=color,
        linewidth=lw,
        zorder=6,
    )
    ax.add_patch(arrow)

    if label:
        lx, ly = label_pos if label_pos else ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color="#0F172A",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "#FFFFFF",
                "edgecolor": "#CBD5E1",
                "linewidth": 0.9,
            },
            zorder=7,
        )


def generate_architecture_diagram() -> None:
    """Construye y guarda el diagrama formal de arquitectura en 300 DPI."""
    plt.rcParams["font.family"] = "DejaVu Sans"

    fig, ax = plt.subplots(figsize=(16.5, 11.4), dpi=300)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # =========================================================================
    # TÍTULO PRINCIPAL Y SUBTÍTULO
    # =========================================================================
    ax.text(
        0.50,
        0.972,
        "Arquitectura Medallón Serverless de Big Data y Deep Learning — Monitoreo LULC Tlaxcala (2018 vs. 2025)",
        ha="center",
        va="center",
        fontsize=14.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.50,
        0.946,
        "Pipeline reproducible de costo $0: Data Lake (Google Drive)  •  Apache Parquet (Snappy)  •  Google BigQuery Sandbox  •  PyTorch GPU (Colab)  •  BI & Geoespacial en Python",
        ha="center",
        va="center",
        fontsize=9.3,
        color="#475569",
    )

    # Coordenadas comunes de bandas
    band_x = 0.015
    band_w = 0.970
    content_x0 = 0.125

    # =========================================================================
    # CAPA 1: BRONZE — INGESTA Y DATA LAKE
    # =========================================================================
    y1, h1 = 0.775, 0.145
    draw_layer_band(
        ax,
        band_x,
        y1,
        band_w,
        h1,
        "CAPA 1\nBRONZE\n(Ingesta)",
        band_bg="#FFF7ED",
        band_border="#D97706",
        badge_bg="#B45309",
    )

    draw_box(
        ax,
        content_x0,
        y1 + 0.016,
        0.265,
        h1 - 0.032,
        "Fuente A: EuroSAT RGB (Zenodo)",
        [
            "• 27,000 imágenes Sentinel-2 (.jpg, 64×64 px)",
            "• 10 clases LULC | Resolución 10 m/px",
            "• 331.8 millones de valores de píxel",
        ],
        facecolor="#FFFFFF",
        edgecolor="#D97706",
        header_fill="#C2410C",
    )

    draw_box(
        ax,
        content_x0 + 0.288,
        y1 + 0.016,
        0.285,
        h1 - 0.032,
        "Fuente B: Planetary Computer STAC API",
        [
            "• Colección sentinel-2-l2a (AOI La Malinche–Tlaxcala)",
            "• Temporada seca: T1 = 2018 y T2 = 2025 (< 5% nubes)",
            "• Bandas B04, B03, B02 (10 m) + máscara SCL (20 m)",
        ],
        facecolor="#FFFFFF",
        edgecolor="#D97706",
        header_fill="#C2410C",
    )

    draw_box(
        ax,
        content_x0 + 0.608,
        y1 + 0.016,
        0.238,
        h1 - 0.032,
        "Data Lake Compartido (Google Drive)",
        [
            "• Carpeta /BigData_Tlaxcala/raw/",
            "• EuroSAT_RGB.zip + GeoTIFF 2018/2025",
            "• Auditoría JSON de integridad Bronze",
        ],
        facecolor="#FEF3C7",
        edgecolor="#B45309",
        header_fill="#92400E",
    )

    # Flechas Fuente A & Fuente B -> Data Lake (Google Drive)
    draw_arrow(
        ax,
        (content_x0 + 0.578, y1 + h1 / 2),
        (content_x0 + 0.604, y1 + h1 / 2),
        color="#B45309",
    )
    # Arco limpio desde Fuente A por encima/debajo hacia Data Lake sin implicar A -> B
    draw_arrow(
        ax,
        (content_x0 + 0.132, y1 + h1 - 0.012),
        (content_x0 + 0.727, y1 + h1 - 0.012),
        color="#B45309",
        rad=-0.06,
        lw=1.5,
    )

    # =========================================================================
    # CAPA 2: SILVER — PROCESAMIENTO Y FORMATO COLUMNAR
    # =========================================================================
    y2, h2 = 0.595, 0.140
    draw_layer_band(
        ax,
        band_x,
        y2,
        band_w,
        h2,
        "CAPA 2\nSILVER\n(Parquet)",
        band_bg="#F1F5F9",
        band_border="#475569",
        badge_bg="#334155",
    )

    draw_box(
        ax,
        content_x0,
        y2 + 0.015,
        0.275,
        h2 - 0.030,
        "Validación EuroSAT & Split Estratificado",
        [
            "• Auditoría integridad (0 corruptas, hash MD5)",
            "• Estadísticas radiométricas RGB + brillo",
            "• Partición estratificada 70/15/15 (seed = 42)",
        ],
        facecolor="#FFFFFF",
        edgecolor="#475569",
        header_fill="#475569",
    )

    draw_box(
        ax,
        content_x0 + 0.295,
        y2 + 0.015,
        0.305,
        h2 - 0.030,
        "Calibración PB 05.11 & Teselado UTM 14N",
        [
            "• Corrección radiométrica 2025 (−1000 DN, PB 05.11)",
            "• Reproyección EPSG:32614 (10 m/px) y grid 64×64 px",
            "• 1,401 celdas pareadas × 2 años (40.96 ha/celda = 57,385 ha)",
        ],
        facecolor="#FFFFFF",
        edgecolor="#475569",
        header_fill="#475569",
    )

    draw_box(
        ax,
        content_x0 + 0.620,
        y2 + 0.015,
        0.226,
        h2 - 0.030,
        "Apache Parquet (Snappy)",
        [
            "• /BigData_Tlaxcala/silver/parquet/",
            "• eurosat_metadata.parquet (27,000)",
            "• tlaxcala_tiles.parquet (2,802)",
        ],
        facecolor="#E2E8F0",
        edgecolor="#334155",
        header_fill="#1E293B",
    )

    draw_arrow(
        ax,
        (content_x0 + 0.604, y2 + h2 / 2),
        (content_x0 + 0.616, y2 + h2 / 2),
        color="#334155",
    )
    draw_arrow(
        ax,
        (content_x0 + 0.138, y2 + 0.014),
        (content_x0 + 0.733, y2 + 0.014),
        color="#475569",
        rad=0.055,
        lw=1.4,
    )

    # Flechas Bronze -> Silver
    draw_arrow(
        ax,
        (content_x0 + 0.132, y1 + 0.012),
        (content_x0 + 0.132, y2 + h2 - 0.010),
        color="#64748B",
        label="27,000 imgs",
        label_pos=(content_x0 + 0.132, (y1 + y2 + h2) / 2),
    )
    draw_arrow(
        ax,
        (content_x0 + 0.440, y1 + 0.012),
        (content_x0 + 0.440, y2 + h2 - 0.010),
        color="#64748B",
        label="GeoTIFF 2018 & 2025",
        label_pos=(content_x0 + 0.440, (y1 + y2 + h2) / 2),
    )

    # =========================================================================
    # CAPA 3: DATA WAREHOUSE & EDA (GOOGLE BIGQUERY SANDBOX)
    # =========================================================================
    y3, h3 = 0.415, 0.140
    draw_layer_band(
        ax,
        band_x,
        y3,
        band_w,
        h3,
        "CAPA 3\nBIGQUERY\nSANDBOX\n(DWH / EDA)",
        band_bg="#EFF6FF",
        band_border="#2563EB",
        badge_bg="#1D4ED8",
    )

    draw_box(
        ax,
        content_x0,
        y3 + 0.015,
        0.415,
        h3 - 0.030,
        "Tablas Silver en BigQuery (bigdata-tlaxcala-lulc.landcover_tlaxcala)",
        [
            "• eurosat_metadata (27,000 filas, clusterizada por label)",
            "• tlaxcala_tiles (2,802 filas, clusterizada por capture_year, tile_id + GEOGRAPHY)",
            "• Carga idempotente batch load_table_from_file (WRITE_TRUNCATE, cero DML)",
        ],
        facecolor="#FFFFFF",
        edgecolor="#2563EB",
        header_fill="#1D4ED8",
    )

    draw_box(
        ax,
        content_x0 + 0.438,
        y3 + 0.015,
        0.408,
        h3 - 0.030,
        "Análisis Exploratorio SQL (v_eda_clases + Auditoría Espacial)",
        [
            "• Vista v_eda_clases: balance 10 clases, splits 70/15/15 y perfil RGB",
            "• Validación emparejamiento 1:1 (1,401 pares) y extensión ST_BOUNDINGBOX",
            "• Consistencia radiométrica 2018 vs. 2025 y consultas sin Storage API",
        ],
        facecolor="#DBEAFE",
        edgecolor="#1D4ED8",
        header_fill="#1E40AF",
    )

    draw_arrow(
        ax,
        (content_x0 + 0.733, y2 + 0.012),
        (content_x0 + 0.340, y3 + h3 - 0.010),
        color="#1D4ED8",
        label="Batch Parquet → BigQuery (WRITE_TRUNCATE)",
        label_pos=(0.56, (y2 + y3 + h3) / 2),
        rad=-0.06,
    )
    draw_arrow(
        ax,
        (content_x0 + 0.419, y3 + h3 / 2),
        (content_x0 + 0.434, y3 + h3 / 2),
        color="#1D4ED8",
    )

    # =========================================================================
    # CAPA 4: MODELADO DEEP LEARNING E INFERENCIA (GOOGLE COLAB GPU)
    # =========================================================================
    y4, h4 = 0.228, 0.145
    draw_layer_band(
        ax,
        band_x,
        y4,
        band_w,
        h4,
        "CAPA 4\nCOLAB GPU\n(PyTorch +\nGrad-CAM)",
        band_bg="#F5F3FF",
        band_border="#7C3AED",
        badge_bg="#6D28D9",
    )

    draw_box(
        ax,
        content_x0,
        y4 + 0.015,
        0.415,
        h4 - 0.030,
        "Etapa 3: Entrenamiento Comparativo CNN (PyTorch + timm + AMP)",
        [
            "• ResNet50 (23.5M params, F1=98.90%) vs. EfficientNet-B0 (4.0M, F1=98.99%)",
            "• Evaluación en Test (4,050 imgs) + Prueba de McNemar (p = 0.7705 → empate)",
            "• Ganador: EfficientNet-B0 (0.60 ms/img, 15.6 MB) + Grad-CAM EuroSAT",
        ],
        facecolor="#FFFFFF",
        edgecolor="#7C3AED",
        header_fill="#6D28D9",
    )

    draw_box(
        ax,
        content_x0 + 0.438,
        y4 + 0.015,
        0.408,
        h4 - 0.030,
        "Etapa 4: Inferencia Bitemporal & Precalculo Visual (2018 vs. 2025)",
        [
            "• Inferencia con EfficientNet-B0 en 2,802 parches (Top-1, Top-2, Top-3 Softmax)",
            "• 562 cambios finos (10 clases) | 327 cambios macro (4 macro-categorías)",
            "• Precalculo de 240 PNGs Grad-CAM (60 celdas) + mosaicos RGB (< 15 MB)",
        ],
        facecolor="#EDE9FE",
        edgecolor="#6D28D9",
        header_fill="#5B21B6",
    )

    draw_arrow(
        ax,
        (content_x0 + 0.205, y3 + 0.012),
        (content_x0 + 0.205, y4 + h4 - 0.010),
        color="#6D28D9",
        label="Splits + Tiles (SSD /content/)",
        label_pos=(content_x0 + 0.205, (y3 + y4 + h4) / 2),
    )
    draw_arrow(
        ax,
        (content_x0 + 0.419, y4 + h4 / 2),
        (content_x0 + 0.434, y4 + h4 / 2),
        color="#6D28D9",
    )

    # =========================================================================
    # CAPA 5: GOLD & VISUALIZACIÓN BI Y GEOESPACIAL UNIFICADA EN PYTHON
    # =========================================================================
    y5, h5 = 0.044, 0.150
    draw_layer_band(
        ax,
        band_x,
        y5,
        band_w,
        h5,
        "CAPA 5\nGOLD &\nBI / APP\nPYTHON",
        band_bg="#ECFDF5",
        band_border="#059669",
        badge_bg="#047857",
    )

    draw_box(
        ax,
        content_x0,
        y5 + 0.016,
        0.340,
        h5 - 0.032,
        "Capa Gold en BigQuery (Tablas + 5 Vistas SQL)",
        [
            "• Tablas: model_evaluation_metrics, eurosat_test_predictions,",
            "  bitemporal_predictions (10 clases + 4 macro-categorías)",
            "• Vistas: v_eda_clases, v_matriz_confusion, v_deteccion_cambios,",
            "  v_matriz_transicion_hectareas, v_alertas_alta_confianza",
        ],
        facecolor="#FEF9C3",
        edgecolor="#CA8A04",
        header_fill="#A16207",
        body_size=7.8,
    )

    draw_box(
        ax,
        content_x0 + 0.365,
        y5 + 0.016,
        0.228,
        h5 - 0.032,
        "Tableros Ejecutivos BI (Python)",
        [
            "• Consultas en vivo a BigQuery",
            "• Panel 1: EDA y gobernanza",
            "• Panel 2: CNNs y confusión",
            "• Panel 3: Monitoreo Tlaxcala (300 DPI)",
        ],
        facecolor="#FFFFFF",
        edgecolor="#059669",
        header_fill="#047857",
        body_size=7.8,
    )

    draw_box(
        ax,
        content_x0 + 0.614,
        y5 + 0.016,
        0.232,
        h5 - 0.032,
        "App Web Streamlit (< 1 GB RAM)",
        [
            "• Comparador 2018 vs. 2025 + Folium",
            "• Inspector Grad-CAM + Top-3",
            "• Analítica territorial y CNNs (Plotly)",
            "• Pestaña EDA y gobernanza (CSV)",
        ],
        facecolor="#FFFFFF",
        edgecolor="#059669",
        header_fill="#0F766E",
        body_size=7.8,
    )

    # Flechas Colab -> Gold y Gold -> Dual Viz
    draw_arrow(
        ax,
        (content_x0 + 0.250, y4 + 0.012),
        (content_x0 + 0.170, y5 + h5 - 0.010),
        color="#A16207",
        label="Parquet Gold → BigQuery",
        label_pos=(content_x0 + 0.170, (y4 + y5 + h5) / 2),
    )
    draw_arrow(
        ax,
        (content_x0 + 0.660, y4 + 0.012),
        (content_x0 + 0.728, y5 + h5 - 0.010),
        color="#0F766E",
        label="PNGs Grad-CAM + Mosaicos (12.4 MB)",
        label_pos=(content_x0 + 0.720, (y4 + y5 + h5) / 2),
    )
    draw_arrow(
        ax,
        (content_x0 + 0.344, y5 + h5 / 2),
        (content_x0 + 0.361, y5 + h5 / 2),
        color="#047857",
    )
    draw_arrow(
        ax,
        (content_x0 + 0.250, y5 + 0.014),
        (content_x0 + 0.730, y5 + 0.014),
        color="#0F766E",
        label="Consultas SQL en vivo (create_bqstorage_client=False)",
        label_pos=(content_x0 + 0.490, y5 - 0.014),
        rad=0.065,
        lw=1.7,
    )

    # Pie institucional discreto
    ax.text(
        0.50,
        0.008,
        "IPN – UPIIT Campus Tlaxcala | Ingeniería en Inteligencia Artificial (Big Data) | Proyecto GCP: bigdata-tlaxcala-lulc.landcover_tlaxcala",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#64748B",
        style="italic",
    )

    OUT_DOCS.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DOCS, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    shutil.copy2(OUT_DOCS, OUT_REPORT)
    print(f"[OK] Diagrama guardado en: {OUT_DOCS} ({OUT_DOCS.stat().st_size / 1024:.1f} KB)")
    print(f"[OK] Copia guardada en:    {OUT_REPORT} ({OUT_REPORT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    generate_architecture_diagram()
