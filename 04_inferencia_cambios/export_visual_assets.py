"""
Módulo auxiliar de generación de figuras HD y empaquetado visual (Etapa 4).

Provee funciones reutilizables (utilizadas desde `run_bitemporal_inference.ipynb`
en Google Colab y disponibles para regeneración local desde BigQuery) para:
  1. Mapear las 10 clases EuroSAT a las 4 macro-categorías ecológicas y asignar
     la `categoria_cambio` consistente con `02_gold_views.sql`.
  2. Generar las 4 figuras HD (300 DPI) del análisis bitemporal 2018 vs. 2025:
       - `cambios_macro_2018_2025.png`
       - `cambios_matriz_transicion.png`
       - `cambios_mapa_espacial_tlaxcala.png`
       - `cambios_ejemplos_gradcam_tlaxcala.png`
  3. Empaquetar todos los activos ligeros Grad-CAM y figuras HD en un único ZIP
     listo para extraer directamente en el repositorio local.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns


TILE_AREA_HA = 40.96

CLASS_ORDER: List[str] = [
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

MACRO_ORDER: List[str] = [
    "Bosque",
    "Urbano_Infraestructura",
    "Agricola_Vegetacion_Abierta",
    "Cuerpos_Agua",
]

MACRO_LABELS_ES: Dict[str, str] = {
    "Bosque": "Bosque",
    "Urbano_Infraestructura": "Urbano e\nInfraestructura",
    "Agricola_Vegetacion_Abierta": "Agrícola y\nVeg. Abierta",
    "Cuerpos_Agua": "Cuerpos de\nAgua",
}

MACRO_MAP: Dict[str, str] = {
    "Forest": "Bosque",
    "Residential": "Urbano_Infraestructura",
    "Industrial": "Urbano_Infraestructura",
    "Highway": "Urbano_Infraestructura",
    "AnnualCrop": "Agricola_Vegetacion_Abierta",
    "PermanentCrop": "Agricola_Vegetacion_Abierta",
    "Pasture": "Agricola_Vegetacion_Abierta",
    "HerbaceousVegetation": "Agricola_Vegetacion_Abierta",
    "River": "Cuerpos_Agua",
    "SeaLake": "Cuerpos_Agua",
}

MACRO_COLORS: Dict[str, str] = {
    "Bosque": "#1E8449",
    "Urbano_Infraestructura": "#C0392B",
    "Agricola_Vegetacion_Abierta": "#D4AC0D",
    "Cuerpos_Agua": "#2E86C1",
}

CHANGE_COLORS: Dict[str, str] = {
    "Perdida_Forestal": "#C0392B",
    "Expansion_Urbana_Industrial": "#E67E22",
    "Recuperacion_Forestal": "#1E8449",
    "Otra_Transicion": "#8E44AD",
    "Sin_Cambio_Macro": "#D5D8DC",
}

CHANGE_LABELS_ES: Dict[str, str] = {
    "Perdida_Forestal": "Pérdida Forestal",
    "Expansion_Urbana_Industrial": "Expansión Urbana / Industrial",
    "Recuperacion_Forestal": "Recuperación Forestal",
    "Otra_Transicion": "Otra Transición Macro",
    "Sin_Cambio_Macro": "Sin Cambio Macro (Estable)",
}


def map_to_macro_class(label: str) -> str:
    """Convierte una clase EuroSAT (10 clases) en su macro-categoría ecológica."""
    return MACRO_MAP.get(str(label), "Otro")


def classify_change_category(macro_2018: str, macro_2025: str) -> str:
    """Replica exactamente la lógica SQL de `categoria_cambio` en `02_gold_views.sql`."""
    if macro_2018 == "Bosque" and macro_2025 != "Bosque":
        return "Perdida_Forestal"
    if macro_2018 != "Urbano_Infraestructura" and macro_2025 == "Urbano_Infraestructura":
        return "Expansion_Urbana_Industrial"
    if macro_2018 != "Bosque" and macro_2025 == "Bosque":
        return "Recuperacion_Forestal"
    if macro_2018 == macro_2025:
        return "Sin_Cambio_Macro"
    return "Otra_Transicion"


def compute_macro_balance_table(df_changes: pd.DataFrame) -> pd.DataFrame:
    """Calcula celdas, hectáreas 2018 vs. 2025 y balance neto (Delta ha) por macro-categoría."""
    area_col = "area_hectares" if "area_hectares" in df_changes.columns else None
    rows = []
    for macro in MACRO_ORDER:
        m18 = df_changes["macro_clase_2018"] == macro
        m25 = df_changes["macro_clase_2025"] == macro
        c18 = int(m18.sum())
        c25 = int(m25.sum())
        ha18 = float(df_changes.loc[m18, area_col].sum()) if area_col else c18 * TILE_AREA_HA
        ha25 = float(df_changes.loc[m25, area_col].sum()) if area_col else c25 * TILE_AREA_HA
        delta_ha = ha25 - ha18
        pct_change = (delta_ha / ha18 * 100.0) if ha18 > 0 else 0.0
        rows.append(
            {
                "macro_categoria": macro,
                "celdas_2018": c18,
                "hectareas_2018": round(ha18, 2),
                "celdas_2025": c25,
                "hectareas_2025": round(ha25, 2),
                "delta_celdas": c25 - c18,
                "delta_hectareas": round(delta_ha, 2),
                "delta_pct": round(pct_change, 2),
            }
        )
    return pd.DataFrame(rows)


def plot_macro_hectares_comparison(
    df_changes: pd.DataFrame,
    out_path: Union[str, Path],
    model_name: str,
    dpi: int = 300,
) -> Path:
    """
    Genera `cambios_macro_2018_2025.png` (300 DPI):
      - Panel A: Comparativa de superficie (hectáreas) 2018 vs. 2025 por macro-categoría.
      - Panel B: Balance neto territorial (Delta ha = ha_2025 - ha_2018).
    """
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)

    df_bal = compute_macro_balance_table(df_changes)
    x = np.arange(len(df_bal))
    labels = [MACRO_LABELS_ES[m] for m in df_bal["macro_categoria"]]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.2, 5.6), gridspec_kw={"width_ratios": [1.2, 1.0]}
    )

    # Panel A: 2018 vs 2025 en hectáreas
    w = 0.36
    b18 = ax1.bar(
        x - w / 2,
        df_bal["hectareas_2018"],
        width=w,
        color="#34495E",
        edgecolor="white",
        label="2018 (T1 — Base)",
    )
    b25 = ax1.bar(
        x + w / 2,
        df_bal["hectareas_2025"],
        width=w,
        color="#2E86C1",
        edgecolor="white",
        label="2025 (T2 — Actual)",
    )

    max_ha = max(float(df_bal[["hectareas_2018", "hectareas_2025"]].to_numpy().max()), 100.0)
    for bars in (b18, b25):
        for bar in bars:
            val = bar.get_height()
            ax1.annotate(
                f"{val:,.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylim(0, max_ha * 1.16)
    ax1.set_ylabel("Superficie estimada (hectáreas)")
    ax1.set_title("A. Cobertura por Macro-Categoría (2018 vs. 2025)", fontweight="bold")
    ax1.legend(frameon=True, loc="upper right")

    # Panel B: Balance neto Delta ha
    deltas = df_bal["delta_hectareas"].to_numpy()
    bar_colors = []
    for macro, d in zip(df_bal["macro_categoria"], deltas):
        if macro == "Bosque":
            bar_colors.append("#C0392B" if d < 0 else "#1E8449")
        elif macro == "Urbano_Infraestructura":
            bar_colors.append("#E67E22" if d > 0 else "#2E86C1")
        else:
            bar_colors.append("#1E8449" if d >= 0 else "#7F8C8D")

    y_pos = np.arange(len(df_bal))
    ax2.barh(y_pos, deltas, color=bar_colors, edgecolor="white", height=0.56)
    ax2.axvline(0, color="#2C3E50", linewidth=1.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9.2)
    ax2.invert_yaxis()

    pad = max(float(np.abs(deltas).max()) * 0.25, 250.0)
    ax2.set_xlim(min(float(deltas.min()), 0.0) - pad, max(float(deltas.max()), 0.0) + pad)
    for idx, (d, pct) in enumerate(zip(deltas, df_bal["delta_pct"])):
        ha_align = "left" if d >= 0 else "right"
        offset = 6 if d >= 0 else -6
        ax2.annotate(
            f"{d:+,.1f} ha ({pct:+.1f}%)",
            xy=(d, idx),
            xytext=(offset, 0),
            textcoords="offset points",
            ha=ha_align,
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color="#1C2833",
        )

    ax2.set_xlabel(r"Balance neto $\Delta$ hectáreas ($\mathrm{ha}_{2025} - \mathrm{ha}_{2018}$)")
    ax2.set_title("B. Balance Territorial Neto (2018 → 2025)", fontweight="bold")

    total_ha = float(df_changes["area_hectares"].sum()) if "area_hectares" in df_changes.columns else len(df_changes) * TILE_AREA_HA
    fig.suptitle(
        f"Evolución de Cobertura del Suelo en La Malinche – Tlaxcala ({len(df_changes):,} celdas = {total_ha:,.1f} ha) | Modelo: {model_name}",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_file, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_file


def plot_transition_matrices(
    df_trans: pd.DataFrame,
    out_path: Union[str, Path],
    model_name: str,
    dpi: int = 300,
) -> Path:
    """
    Genera `cambios_matriz_transicion.png` (300 DPI):
      - Panel A: Matriz de transición robusta 4x4 en hectáreas (macro-categorías).
      - Panel B: Matriz de transición detallada 10x10 en hectáreas (clases EuroSAT).
    """
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", context="paper", font_scale=1.02)

    # Matriz 4x4 macro
    mat4 = (
        df_trans.pivot_table(
            index="macro_clase_2018",
            columns="macro_clase_2025",
            values="hectareas_totales",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reindex(index=MACRO_ORDER, columns=MACRO_ORDER, fill_value=0.0)
    )

    # Matriz 10x10 detallada
    mat10 = (
        df_trans.pivot_table(
            index="clase_2018",
            columns="clase_2025",
            values="hectareas_totales",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reindex(index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0.0)
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(17.2, 6.8), gridspec_kw={"width_ratios": [1.0, 1.45]}
    )

    macro_short = ["Bosque", "Urbano/Infr.", "Agríc./Veg.Ab.", "Agua"]
    sns.heatmap(
        mat4,
        annot=True,
        fmt=",.0f",
        cmap="YlGnBu",
        linewidths=0.6,
        linecolor="white",
        xticklabels=macro_short,
        yticklabels=macro_short,
        cbar_kws={"label": "Hectáreas (ha)"},
        annot_kws={"size": 9.5, "weight": "bold"},
        ax=ax1,
    )
    ax1.set_title("A. Matriz Robusta 4×4 (Macro-Categorías, ha)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Macro-Categoría 2025", fontweight="bold")
    ax1.set_ylabel("Macro-Categoría 2018", fontweight="bold")
    ax1.tick_params(axis="x", rotation=25)
    ax1.tick_params(axis="y", rotation=0)

    cls_short = [c.replace("HerbaceousVegetation", "HerbaceousVeg") for c in CLASS_ORDER]
    sns.heatmap(
        mat10,
        annot=True,
        fmt=".0f",
        cmap="YlOrRd",
        linewidths=0.4,
        linecolor="#F2F3F4",
        xticklabels=cls_short,
        yticklabels=cls_short,
        cbar_kws={"label": "Hectáreas (ha)"},
        annot_kws={"size": 7.4},
        ax=ax2,
    )
    ax2.set_title("B. Matriz Detallada 10×10 (Clases EuroSAT, ha)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Clase Predicha 2025", fontweight="bold")
    ax2.set_ylabel("Clase Predicha 2018", fontweight="bold")
    ax2.tick_params(axis="x", rotation=40, labelsize=8.4)
    ax2.tick_params(axis="y", rotation=0, labelsize=8.4)

    fig.suptitle(
        f"Matrices de Transición de Cobertura de Suelo en Tlaxcala (2018 → 2025, Hectáreas) | Modelo: {model_name}",
        fontsize=13.2,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_file, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_file


def plot_spatial_change_map(
    df_changes: pd.DataFrame,
    out_path: Union[str, Path],
    model_name: str,
    conf_threshold: float = 0.80,
    dpi: int = 300,
) -> Path:
    """
    Genera `cambios_mapa_espacial_tlaxcala.png` (300 DPI):
      - Panel A: Mapa espacial de cobertura 2025 (4 macro-categorías) sobre las 1,401 celdas.
      - Panel B: Mapa espacial de cambios estructurales 2018 -> 2025 resaltando
        pérdida forestal, expansión urbana, recuperación forestal y alertas >= 80%.
    """
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.8), sharex=True, sharey=True)

    # Panel A: Cobertura macro 2025
    for macro in MACRO_ORDER:
        sub = df_changes[df_changes["macro_clase_2025"] == macro]
        if sub.empty:
            continue
        ax1.scatter(
            sub["centroid_lon"],
            sub["centroid_lat"],
            s=36,
            marker="s",
            c=MACRO_COLORS.get(macro, "#7F8C8D"),
            alpha=0.92,
            edgecolors="none",
            label=f"{macro.replace('_', ' ')} ({len(sub):,})",
        )
    ax1.set_title("A. Cobertura Macro-Ecológica 2025 (1,401 celdas)", fontweight="bold", pad=8)
    ax1.set_xlabel("Longitud (° Oeste, WGS84)")
    ax1.set_ylabel("Latitud (° Norte, WGS84)")
    ax1.set_aspect("equal", adjustable="box")
    ax1.legend(loc="lower left", frameon=True, fontsize=8.4, markerscale=1.2)

    # Panel B: Cambios estructurales 2018 -> 2025
    draw_order = [
        ("Sin_Cambio_Macro", 28, 0.55, "none", 0.0),
        ("Otra_Transicion", 42, 0.90, "white", 0.35),
        ("Recuperacion_Forestal", 44, 0.92, "white", 0.35),
        ("Expansion_Urbana_Industrial", 48, 0.95, "white", 0.4),
        ("Perdida_Forestal", 52, 0.98, "white", 0.45),
    ]
    for cat, size, alpha, ec, lw in draw_order:
        sub = df_changes[df_changes["categoria_cambio"] == cat]
        if sub.empty:
            continue
        ax2.scatter(
            sub["centroid_lon"],
            sub["centroid_lat"],
            s=size,
            marker="s",
            c=CHANGE_COLORS.get(cat, "#7F8C8D"),
            alpha=alpha,
            edgecolors=ec,
            linewidths=lw,
            label=f"{CHANGE_LABELS_ES.get(cat, cat)} ({len(sub):,})",
        )

    # Resaltar borde negro en alertas de alta confianza (cambio_macro y conf >= 0.80)
    alerts = df_changes[
        (df_changes["cambio_macro"].astype(bool))
        & (df_changes["confianza_conjunta"] >= conf_threshold)
    ]
    if not alerts.empty:
        ax2.scatter(
            alerts["centroid_lon"],
            alerts["centroid_lat"],
            s=66,
            marker="s",
            facecolors="none",
            edgecolors="#111111",
            linewidths=0.95,
            label=f"Alerta alta conf. >= {int(conf_threshold*100)}% ({len(alerts):,})",
        )

    ax2.set_title("B. Cambios Estructurales Detectados (2018 → 2025)", fontweight="bold", pad=8)
    ax2.set_xlabel("Longitud (° Oeste, WGS84)")
    ax2.set_aspect("equal", adjustable="box")
    ax2.legend(loc="lower left", frameon=True, fontsize=8.0, markerscale=1.05)

    # Anotación geográfica de referencia: Volcán La Malinche (este del AOI)
    for ax in (ax1, ax2):
        ax.annotate(
            "Faldas Volcán\nLa Malinche →",
            xy=(-98.005, 19.235),
            xytext=(-98.085, 19.275),
            fontsize=8.2,
            fontweight="bold",
            color="#1B4F72",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#AED6F1", alpha=0.85),
            arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=1.0),
        )

    fig.suptitle(
        f"Distribución Espacial de Cobertura y Cambios Territoriales — La Malinche – Tlaxcala ({model_name})",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_file, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_file


def plot_bitemporal_gradcam_cases(
    cases: Sequence[Dict[str, object]],
    out_path: Union[str, Path],
    model_name: str,
    dpi: int = 300,
) -> Path:
    """
    Genera `cambios_ejemplos_gradcam_tlaxcala.png` (300 DPI) con un panel 4x4
    (4 casos reales de cambio de alta confianza x [RGB 2018, CAM 2018, RGB 2025, CAM 2025]).
    """
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    def _load_rgb(obj) -> np.ndarray:
        if isinstance(obj, np.ndarray):
            return obj
        return np.asarray(Image.open(obj).convert("RGB"))

    n_rows = max(len(cases), 1)
    fig, axes = plt.subplots(
        n_rows,
        4,
        figsize=(13.8, 3.35 * n_rows + 0.9),
        gridspec_kw={"wspace": 0.12, "hspace": 0.36},
    )
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    headers = [
        "Sentinel-2 RGB (2018)",
        "Grad-CAM (2018)",
        "Sentinel-2 RGB (2025)",
        "Grad-CAM (2025)",
    ]

    for r, case in enumerate(cases):
        cat = str(case["categoria_cambio"])
        accent = CHANGE_COLORS.get(cat, "#34495E")
        imgs = [
            _load_rgb(case["orig_2018"]),
            _load_rgb(case["cam_2018"]),
            _load_rgb(case["orig_2025"]),
            _load_rgb(case["cam_2025"]),
        ]
        for c, img in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(accent if c in (0, 2) else "#BDC3C7")
                sp.set_linewidth(1.6 if c in (0, 2) else 1.0)
            if r == 0:
                ax.set_title(headers[c], fontsize=10.8, fontweight="bold", pad=8)

        axes[r, 0].set_ylabel(
            f"{case['tile_id']}\n({float(case['centroid_lat']):.4f}, {float(case['centroid_lon']):.4f})\n{CHANGE_LABELS_ES.get(cat, cat)}",
            fontsize=8.8,
            fontweight="bold",
            color=accent,
            labelpad=8,
        )
        axes[r, 0].set_xlabel(
            f"2018: {case['clase_2018']} [{case['macro_clase_2018']}] ({float(case['conf_2018'])*100:.1f}%)",
            fontsize=8.2,
            color="#2C3E50",
        )
        axes[r, 2].set_xlabel(
            f"2025: {case['clase_2025']} [{case['macro_clase_2025']}] ({float(case['conf_2025'])*100:.1f}%)",
            fontsize=8.2,
            color="#2C3E50",
        )
        conf_j = min(float(case["conf_2018"]), float(case["conf_2025"]))
        axes[r, 3].set_xlabel(
            f"Confianza conjunta: {conf_j*100:.1f}%",
            fontsize=8.3,
            fontweight="bold",
            color=accent,
        )

    fig.suptitle(
        f"Casos Reales de Cambio Territorial en Tlaxcala (2018 vs. 2025) — Explicabilidad Grad-CAM ({model_name})",
        fontsize=13.2,
        fontweight="bold",
        y=0.992,
    )
    fig.subplots_adjust(top=0.93, bottom=0.05, left=0.12, right=0.98)
    fig.savefig(out_file, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_file


def package_colab_results_zip(
    gradcam_dir: Union[str, Path],
    figures_dir: Union[str, Path],
    output_zip: Union[str, Path],
    extra_files: Optional[Sequence[Tuple[Union[str, Path], str]]] = None,
) -> Dict[str, object]:
    """
    Empaqueta los activos ligeros Grad-CAM y todas las figuras HD del reporte en
    un único archivo ZIP listo para descargar y extraer en la raíz del repositorio:
      - `05_app_streamlit/assets/gradcam/*.png`
      - `reporte/figuras/*.png`
      - `extra_files` opcionales (ej. `winner_config.json`, resúmenes)
    """
    gradcam_p = Path(gradcam_dir)
    figures_p = Path(figures_dir)
    out_p = Path(output_zip)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    gradcam_pngs = sorted(gradcam_p.glob("*.png")) if gradcam_p.exists() else []
    figure_pngs = sorted(figures_p.glob("*.png")) if figures_p.exists() else []

    with zipfile.ZipFile(out_p, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in gradcam_pngs:
            zf.write(p, arcname=f"05_app_streamlit/assets/gradcam/{p.name}")
        for p in figure_pngs:
            zf.write(p, arcname=f"reporte/figuras/{p.name}")
        if extra_files:
            for src, arcname in extra_files:
                src_p = Path(src)
                if src_p.exists():
                    zf.write(src_p, arcname=arcname)

    gradcam_mb = sum(p.stat().st_size for p in gradcam_pngs) / (1024.0 * 1024.0)
    figures_mb = sum(p.stat().st_size for p in figure_pngs) / (1024.0 * 1024.0)
    zip_mb = out_p.stat().st_size / (1024.0 * 1024.0)

    return {
        "output_zip": str(out_p),
        "zip_size_mb": round(zip_mb, 2),
        "n_gradcam_pngs": len(gradcam_pngs),
        "gradcam_total_mb": round(gradcam_mb, 2),
        "n_figure_pngs": len(figure_pngs),
        "figures_total_mb": round(figures_mb, 2),
    }
