"""
Aplicación Web Interactiva en Streamlit — Monitoreo Bitemporal LULC Tlaxcala (2018 vs. 2025).

Conectada en vivo a Google BigQuery Sandbox (`bigdata-tlaxcala-lulc.landcover_tlaxcala`)
con activos visuales y mapas Grad-CAM precalculados en GPU (< 15 MB, sin PyTorch en RAM)
para garantizar despliegue ligero y estable en Streamlit Community Cloud (< 1 GB RAM).

Pestañas:
  1. Comparador Antes y Después (2018 vs. 2025) — KPIs, slider satelital y mapa Folium.
  2. Inspector de Predicciones y Explicabilidad (Grad-CAM) — Parches, Grad-CAM y Top-3.
  3. Analítica Territorial y Desempeño de Modelos — Hectáreas, matriz de transición,
     comparativa ResNet50 vs. EfficientNet-B0 (McNemar) y descarga CSV de alertas.
  4. EDA y Gobernanza del Dataset (BigQuery) — Auditoría `v_eda_clases`, splits 70/15/15,
     perfil radiométrico medio RGB y tabla exportable a CSV.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium
from streamlit_image_comparison import image_comparison

from utils_bq import (
    APP_DIR,
    get_connection_metadata,
    load_change_detection,
    load_confusion_matrix,
    load_eda_classes,
    load_high_confidence_alerts,
    load_model_evaluation_metrics,
    load_transition_matrix,
    resolve_asset_path,
)


# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y ESTILOS VISUALES
# ==============================================================================
st.set_page_config(
    page_title="Monitoreo LULC Tlaxcala (2018 vs. 2025)",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
    }
    .hero-banner {
        background: linear-gradient(120deg, #0F172A 0%, #1E3A8A 55%, #0F766E 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.6rem;
        border-radius: 12px;
        margin-bottom: 1.1rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 {
        margin: 0 0 0.25rem 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .hero-banner p {
        margin: 0;
        font-size: 0.94rem;
        color: #E2E8F0;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #1E3A8A;
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.4rem;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #475569;
        font-weight: 600;
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.80rem;
        color: #64748B;
        margin-top: 0.18rem;
    }
    .legend-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.75rem;
        align-items: center;
        padding: 0.55rem 0.85rem;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        margin: 0.45rem 0 0.75rem 0;
        font-size: 0.84rem;
        color: #1E293B;
    }
    .legend-dot {
        display: inline-block;
        width: 11px;
        height: 11px;
        border-radius: 50%;
        margin-right: 5px;
        vertical-align: middle;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==============================================================================
# PALETAS SEMÁNTICAS Y CATÁLOGOS
# ==============================================================================
MACRO_ORDER = [
    "Bosque",
    "Urbano_Infraestructura",
    "Agricola_Vegetacion_Abierta",
    "Cuerpos_Agua",
]

MACRO_LABELS = {
    "Bosque": "Bosque",
    "Urbano_Infraestructura": "Urbano / Infraestructura",
    "Agricola_Vegetacion_Abierta": "Agrícola / Veg. Abierta",
    "Cuerpos_Agua": "Cuerpos de Agua",
}

MACRO_COLORS = {
    "Bosque": "#1B7837",
    "Urbano_Infraestructura": "#D73027",
    "Agricola_Vegetacion_Abierta": "#D99B00",
    "Cuerpos_Agua": "#2166AC",
}

CHANGE_COLORS = {
    "Perdida_Forestal": "#DC2626",
    "Expansion_Urbana_Industrial": "#EA580C",
    "Recuperacion_Forestal": "#16A34A",
    "Otra_Transicion": "#7C3AED",
    "Sin_Cambio_Macro": "#94A3B8",
}

CHANGE_LABELS = {
    "Perdida_Forestal": "Pérdida Forestal",
    "Expansion_Urbana_Industrial": "Expansión Urbana / Industrial",
    "Recuperacion_Forestal": "Recuperación Forestal",
    "Otra_Transicion": "Otra Transición Macro",
    "Sin_Cambio_Macro": "Sin Cambio Macro",
}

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


# ==============================================================================
# FUNCIONES AUXILIARES DE UI Y GRÁFICAS
# ==============================================================================
def render_kpi_card(label: str, value: str, subtitle: str, accent: str = "#1E3A8A") -> None:
    """Renderiza una tarjeta KPI estilizada."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_color_legend(items: Dict[str, str], label_map: Dict[str, str] | None = None) -> None:
    """Renderiza una barra de leyenda horizontal con puntos de color."""
    spans = []
    for key, color in items.items():
        text = label_map.get(key, key) if label_map else key
        spans.append(
            f'<span><span class="legend-dot" style="background:{color};"></span>{text}</span>'
        )
    st.markdown(f'<div class="legend-row">{"".join(spans)}</div>', unsafe_allow_html=True)


def build_folium_map(
    df: pd.DataFrame,
    layer_mode: str,
    only_changes: bool = False,
) -> folium.Map:
    """Construye el mapa interactivo de Folium coloreado según la capa seleccionada."""
    center_lat = float(df["centroid_lat"].mean()) if len(df) else 19.225
    center_lon = float(df["centroid_lon"].mean()) if len(df) else -98.100

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles="OpenStreetMap",
        control_scale=True,
    )
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satélite (Esri)",
    ).add_to(fmap)
    folium.TileLayer(
        tiles="https://tile.opentopomap.org/{z}/{x}/{y}.png",
        attr="OpenTopoMap",
        name="Topográfico (OpenTopoMap)",
    ).add_to(fmap)

    plot_df = df.copy()
    if only_changes and layer_mode == "Cambios macro-ecológicos":
        plot_df = plot_df[plot_df["cambio_macro"] == True]  # noqa: E712

    fg = folium.FeatureGroup(name=layer_mode, show=True)

    for row in plot_df.itertuples(index=False):
        if layer_mode == "Cobertura 2018":
            color = MACRO_COLORS.get(row.macro_clase_2018, "#64748B")
            radius = 4.8
            fill_opacity = 0.78
        elif layer_mode == "Cobertura 2025":
            color = MACRO_COLORS.get(row.macro_clase_2025, "#64748B")
            radius = 4.8
            fill_opacity = 0.78
        elif layer_mode == "Cambios macro-ecológicos":
            color = CHANGE_COLORS.get(row.categoria_cambio, "#94A3B8")
            is_changed = bool(row.cambio_macro)
            radius = 6.0 if is_changed else 3.2
            fill_opacity = 0.88 if is_changed else 0.30
        else:  # Alertas alta confianza (>= 80%)
            color = CHANGE_COLORS.get(row.categoria_cambio, "#DC2626")
            radius = 7.0
            fill_opacity = 0.92

        cat_label = CHANGE_LABELS.get(row.categoria_cambio, row.categoria_cambio)
        m18_label = MACRO_LABELS.get(row.macro_clase_2018, row.macro_clase_2018)
        m25_label = MACRO_LABELS.get(row.macro_clase_2025, row.macro_clase_2025)

        popup_html = f"""
        <div style="font-family: 'Segoe UI', sans-serif; font-size: 12.5px; width: 255px;">
            <div style="font-weight:700; font-size:13.5px; color:#0F172A; border-bottom:1px solid #CBD5E1; padding-bottom:4px; margin-bottom:6px;">
                Celda <code>{row.tile_id}</code> ({row.area_hectares:.2f} ha)
            </div>
            <b>2018 (T1):</b> {row.clase_2018} <i>({row.conf_2018 * 100:.1f}%)</i><br>
            <span style="color:#475569;">Macro 2018: {m18_label}</span><br>
            <b>2025 (T2):</b> {row.clase_2025} <i>({row.conf_2025 * 100:.1f}%)</i><br>
            <span style="color:#475569;">Macro 2025: {m25_label}</span><br>
            <div style="margin-top:6px; padding-top:5px; border-top:1px dashed #CBD5E1;">
                <b>Categoría:</b> <span style="color:{CHANGE_COLORS.get(row.categoria_cambio, '#0F172A')}; font-weight:700;">{cat_label}</span><br>
                <b>Confianza conjunta:</b> {row.confianza_conjunta * 100:.1f}%<br>
                <span style="font-size:11px; color:#64748B;">Coords: {row.centroid_lat:.5f}, {row.centroid_lon:.5f}</span>
            </div>
        </div>
        """

        folium.CircleMarker(
            location=[float(row.centroid_lat), float(row.centroid_lon)],
            radius=radius,
            color=color,
            weight=0.8,
            fill=True,
            fill_color=color,
            fill_opacity=fill_opacity,
            tooltip=f"{row.tile_id}: {row.clase_2018} → {row.clase_2025} ({cat_label})",
            popup=folium.Popup(popup_html, max_width=280),
        ).add_to(fg)

    fg.add_to(fmap)
    folium.LayerControl(collapsed=True).add_to(fmap)
    return fmap


def apply_plotly_theme(fig: go.Figure, **layout_kwargs) -> go.Figure:
    """
    Aplica una paleta de alto contraste (tarjeta blanca con tipografía oscura #0F172A)
    consistente tanto en tema claro como en tema oscuro de Streamlit (usando theme=None).
    """
    base_layout = dict(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", family="Segoe UI, DejaVu Sans, sans-serif", size=12),
        title_font=dict(color="#0F172A", size=14),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
        legend=dict(
            font=dict(color="#0F172A", size=11),
            title_font=dict(color="#0F172A", size=11),
            bgcolor="rgba(255,255,255,0.92)",
        ),
    )
    fig.update_layout(**base_layout)
    fig.update_xaxes(
        title_font=dict(color="#1E293B", size=12),
        tickfont=dict(color="#1E293B", size=11),
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
        automargin=True,
    )
    fig.update_yaxes(
        title_font=dict(color="#1E293B", size=12),
        tickfont=dict(color="#1E293B", size=11),
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
        automargin=True,
    )
    if layout_kwargs:
        fig.update_layout(**layout_kwargs)
    return fig


def plot_top3_probabilities(
    year: int,
    top1_lbl: str,
    top1_p: float,
    top2_lbl: str,
    top2_p: float,
    top3_lbl: str,
    top3_p: float,
    bar_color: str,
) -> go.Figure:
    """Gráfica de barras horizontal Plotly con probabilidades Top-3 Softmax."""
    labels = [str(top1_lbl), str(top2_lbl), str(top3_lbl)]
    probs = [float(top1_p) * 100.0, float(top2_p) * 100.0, float(top3_p) * 100.0]

    fig = go.Figure(
        go.Bar(
            x=probs[::-1],
            y=labels[::-1],
            orientation="h",
            marker_color=["#CBD5E1", "#94A3B8", bar_color],
            text=[f"{p:.1f}%" for p in probs[::-1]],
            textposition="outside",
            textfont=dict(color="#0F172A", size=11),
            cliponaxis=False,
        )
    )
    apply_plotly_theme(
        fig,
        title=dict(text=f"Top-3 Softmax — {year}", font=dict(size=13, color="#0F172A")),
        xaxis=dict(
            title="Probabilidad (%)",
            range=[0, 118],
            showgrid=True,
            gridcolor="#E2E8F0",
            tickfont=dict(color="#1E293B", size=11),
            title_font=dict(color="#1E293B", size=11),
        ),
        yaxis=dict(
            title="",
            tickfont=dict(color="#0F172A", size=11),
            automargin=True,
        ),
        height=225,
        margin=dict(l=14, r=42, t=38, b=34),
    )
    return fig


def compute_balance_and_matrix(
    df_changes: pd.DataFrame,
    granularity: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcula balance 2018 vs. 2025 en hectáreas y matriz de transición en hectáreas."""
    if granularity == "4 Macro-categorías ecológicas":
        c18, c25 = "macro_clase_2018", "macro_clase_2025"
        order = MACRO_ORDER
    else:
        c18, c25 = "clase_2018", "clase_2025"
        order = EUROSAT_CLASSES

    ha18 = df_changes.groupby(c18)["area_hectares"].sum()
    ha25 = df_changes.groupby(c25)["area_hectares"].sum()

    rows = []
    for cat in order:
        v18 = float(ha18.get(cat, 0.0))
        v25 = float(ha25.get(cat, 0.0))
        delta = v25 - v18
        pct = (delta / v18 * 100.0) if v18 > 0 else (100.0 if v25 > 0 else 0.0)
        rows.append(
            {
                "categoria": cat,
                "etiqueta": MACRO_LABELS.get(cat, cat),
                "ha_2018": round(v18, 2),
                "ha_2025": round(v25, 2),
                "delta_ha": round(delta, 2),
                "delta_pct": round(pct, 2),
            }
        )
    df_balance = pd.DataFrame(rows)

    matrix = pd.pivot_table(
        df_changes,
        index=c18,
        columns=c25,
        values="area_hectares",
        aggfunc="sum",
        fill_value=0.0,
    ).reindex(index=order, columns=order, fill_value=0.0)

    return df_balance, matrix


# ==============================================================================
# CARGA DE DATOS EN VIVO DESDE BIGQUERY SANDBOX
# ==============================================================================
with st.sidebar:
    st.markdown("### 🛰️ Big Data LULC Tlaxcala")
    st.caption(
        "IPN – UPIIT Campus Tlaxcala  \n"
        "Ingeniería en Inteligencia Artificial"
    )
    st.divider()

try:
    conn_meta = get_connection_metadata()
    df_eda = load_eda_classes()
    df_changes = load_change_detection()
    df_transitions = load_transition_matrix()
    df_alerts_80 = load_high_confidence_alerts()
    df_metrics = load_model_evaluation_metrics()
    df_cm = load_confusion_matrix()
except Exception as exc:
    st.error(
        "No se pudo establecer conexión con Google BigQuery Sandbox. "
        "Verifica `.env` + `credentials/gcp-key.json` en local o `st.secrets['gcp_service_account']` en la nube."
    )
    st.exception(exc)
    st.stop()

# Detectar modelo ganador desde BigQuery
df_global_metrics = df_metrics[df_metrics["class_name"] == "GLOBAL"].copy()
winner_rows = df_global_metrics[df_global_metrics["is_winner"] == True]  # noqa: E712
winner_name = (
    str(winner_rows["model_name"].iloc[0])
    if len(winner_rows) > 0
    else "efficientnet_b0"
)
winner_f1 = (
    float(winner_rows["f1_score"].iloc[0]) * 100.0
    if len(winner_rows) > 0
    else 98.99
)

with st.sidebar:
    st.markdown("#### Estado de Conexión")
    st.success(f"BigQuery Sandbox conectado\n\n`{conn_meta['project_id']}.{conn_meta['dataset_id']}`")
    st.caption(f"**Autenticación:** {conn_meta['auth_mode']}")
    st.caption(f"**Modelo en producción:** `{winner_name}` (F1-macro {winner_f1:.2f}%)")
    st.caption(
        f"**Cobertura monitoreada:** {len(df_changes):,} celdas × 40.96 ha = "
        f"{df_changes['area_hectares'].sum():,.2f} ha"
    )
    st.caption("**Lectura Sandbox:** `create_bqstorage_client=False`")

    if st.button("🔄 Actualizar consultas BigQuery", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.markdown("#### Macro-categorías Ecológicas")
    for mk in MACRO_ORDER:
        st.markdown(
            f'<span class="legend-dot" style="background:{MACRO_COLORS[mk]};"></span> '
            f'**{MACRO_LABELS[mk]}**',
            unsafe_allow_html=True,
        )

# Encabezado principal
st.markdown(
    """
    <div class="hero-banner">
        <h1>🛰️ Monitoreo Bitemporal de Cobertura de Suelo — La Malinche y Tlaxcala (2018 vs. 2025)</h1>
        <p>Pipeline Serverless Big Data (Sentinel-2 L2A + Apache Parquet + Google BigQuery Sandbox) y Deep Learning Explicable (EfficientNet-B0 + Grad-CAM)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# PESTAÑAS PRINCIPALES
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🗺️ 1. Comparador Antes y Después (2018 vs. 2025)",
        "🔍 2. Inspector de Predicciones y Grad-CAM",
        "📊 3. Analítica Territorial y Modelos CNN (BigQuery)",
        "📈 4. EDA y Gobernanza del Dataset (BigQuery)",
    ]
)

# ------------------------------------------------------------------------------
# PESTAÑA 1: COMPARADOR ANTES Y DESPUÉS (2018 vs. 2025)
# ------------------------------------------------------------------------------
with tab1:
    total_ha = float(df_changes["area_hectares"].sum())
    n_tiles = len(df_changes)
    n_macro_change = int(df_changes["cambio_macro"].sum())
    pct_macro_change = (n_macro_change / n_tiles * 100.0) if n_tiles else 0.0
    ha_macro_change = float(df_changes.loc[df_changes["cambio_macro"] == True, "area_hectares"].sum())  # noqa: E712

    n_forest_loss = int((df_changes["categoria_cambio"] == "Perdida_Forestal").sum())
    ha_forest_loss = n_forest_loss * 40.96

    n_urban_exp = int((df_changes["categoria_cambio"] == "Expansion_Urbana_Industrial").sum())
    ha_urban_exp = n_urban_exp * 40.96

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Superficie Monitoreada",
            f"{total_ha:,.2f} ha",
            f"{n_tiles:,} celdas pareadas 1:1 (64×64 px, UTM 14N)",
            accent="#1E3A8A",
        )
    with k2:
        render_kpi_card(
            "Celdas con Cambio Macro",
            f"{n_macro_change:,} ({pct_macro_change:.1f}%)",
            f"{ha_macro_change:,.2f} ha con transición estructural",
            accent="#7C3AED",
        )
    with k3:
        render_kpi_card(
            "Pérdida Forestal Detectada",
            f"{ha_forest_loss:,.2f} ha",
            f"{n_forest_loss:,} celdas (Bosque → otra macro-clase)",
            accent="#DC2626",
        )
    with k4:
        render_kpi_card(
            "Expansión Urbana / Industrial",
            f"{ha_urban_exp:,.2f} ha",
            f"{n_urban_exp:,} celdas hacia Urbano/Infraestructura",
            accent="#EA580C",
        )

    st.markdown("### Deslizador Satelital Interactivo: Sentinel-2 L2A (2018 vs. 2025)")
    st.caption(
        "Escenas de temporada seca (febrero–abril) calibradas radiométricamente "
        "(2018 PB 02.12 vs. 2025 PB 05.11 con corrección −1000 DN) sobre las faldas de La Malinche y el cinturón urbano-agrícola de Tlaxcala."
    )

    mosaic_2018 = resolve_asset_path("assets/tlaxcala_2018_rgb.png")
    mosaic_2025 = resolve_asset_path("assets/tlaxcala_2025_rgb.png")

    if mosaic_2018 and mosaic_2025:
        _, col_slider, _ = st.columns([0.12, 0.76, 0.12])
        with col_slider:
            image_comparison(
                img1=Image.open(mosaic_2018),
                img2=Image.open(mosaic_2025),
                label1="Sentinel-2 L2A — 2018 (T1)",
                label2="Sentinel-2 L2A — 2025 (T2)",
                width=780,
                starting_position=50,
                show_labels=True,
                make_responsive=True,
                in_memory=True,
            )
    else:
        st.warning(
            "No se encontraron los mosaicos `assets/tlaxcala_2018_rgb.png` y `assets/tlaxcala_2025_rgb.png`."
        )

    st.divider()
    st.markdown("### Mapa Geoespacial Interactivo de Cambios (BigQuery `v_deteccion_cambios`)")

    ctrl_col1, ctrl_col2 = st.columns([2.2, 1.3])
    with ctrl_col1:
        map_layer = st.selectbox(
            "Capa cartográfica a visualizar:",
            options=[
                "Cambios macro-ecológicos",
                "Cobertura 2018",
                "Cobertura 2025",
                "Alertas alta confianza (>= 80%)",
            ],
            index=0,
        )
    with ctrl_col2:
        only_changed_flag = False
        fallback_conf_pct = 80
        if map_layer == "Cambios macro-ecológicos":
            only_changed_flag = st.checkbox(
                "Mostrar únicamente celdas con cambio macro",
                value=False,
            )
        elif map_layer == "Alertas alta confianza (>= 80%)":
            st.metric("Alertas oficiales (≥ 80%)", f"{len(df_alerts_80):,}")

    if map_layer in ("Cobertura 2018", "Cobertura 2025"):
        render_color_legend(MACRO_COLORS, MACRO_LABELS)
        map_source = df_changes
    elif map_layer == "Cambios macro-ecológicos":
        render_color_legend(CHANGE_COLORS, CHANGE_LABELS)
        map_source = df_changes
    else:
        render_color_legend(
            {k: v for k, v in CHANGE_COLORS.items() if k != "Sin_Cambio_Macro"},
            CHANGE_LABELS,
        )
        if len(df_alerts_80) > 0:
            map_source = df_alerts_80
        else:
            st.info(
                "**Hallazgo metodológico (*Domain Shift*):** La vista oficial `v_alertas_alta_confianza` "
                "registra **0 celdas** con cambio macro y confianza conjunta ≥ 80% debido a la menor calibración "
                "de confianza al transferir un clasificador entrenado en EuroSAT (Europa) al altiplano seco de Tlaxcala. "
                "Ajusta el umbral exploratorio abajo para visualizar las transiciones estructurales de mayor confianza."
            )
            fallback_conf_pct = st.slider(
                "Umbral exploratorio de confianza conjunta para visualizar cambios estructurales (%):",
                min_value=0,
                max_value=80,
                value=45,
                step=5,
            )
            map_source = df_changes[
                (df_changes["cambio_macro"] == True)  # noqa: E712
                & (df_changes["confianza_conjunta"] >= fallback_conf_pct / 100.0)
            ]
            st.caption(
                f"Mostrando **{len(map_source):,}** celdas con cambio macro y confianza conjunta ≥ {fallback_conf_pct}%."
            )

    fmap = build_folium_map(map_source, layer_mode=map_layer, only_changes=only_changed_flag)
    st_folium(
        fmap,
        use_container_width=True,
        height=560,
        returned_objects=[],
    )


# ------------------------------------------------------------------------------
# PESTAÑA 2: INSPECTOR DE PREDICCIONES Y EXPLICABILIDAD (GRAD-CAM)
# ------------------------------------------------------------------------------
with tab2:
    st.info(
        "ℹ️ **Arquitectura ligera para despliegue web:** Los mapas de activación **Grad-CAM** "
        "(capa convolucional `conv_head` de `EfficientNet-B0`) fueron precalculados en **Google Colab GPU** "
        "y empaquetados como activos PNG optimizados (< 15 MB totales). Esto permite inspección visual instantánea "
        "sin cargar PyTorch ni pesos neuronales en el límite de 1 GB de RAM de Streamlit Community Cloud."
    )

    df_gc = df_changes[
        df_changes["gradcam_asset_2018"].notna()
        & (df_changes["gradcam_asset_2018"].astype(str).str.strip() != "")
        & df_changes["gradcam_asset_2025"].notna()
        & (df_changes["gradcam_asset_2025"].astype(str).str.strip() != "")
    ].copy()

    # Verificar existencia en disco de ambos activos
    df_gc["cam_2018_path"] = df_gc["gradcam_asset_2018"].apply(resolve_asset_path)
    df_gc["cam_2025_path"] = df_gc["gradcam_asset_2025"].apply(resolve_asset_path)
    df_gc = df_gc[df_gc["cam_2018_path"].notna() & df_gc["cam_2025_path"].notna()].copy()

    if df_gc.empty:
        st.warning(
            "No se encontraron celdas con activos Grad-CAM disponibles en `05_app_streamlit/assets/gradcam/`."
        )
    else:
        available_cats = sorted(df_gc["categoria_cambio"].unique().tolist())
        fcol1, fcol2 = st.columns([1.8, 1.2])
        with fcol1:
            selected_cats = st.multiselect(
                "Filtrar por categoría de cambio macro:",
                options=available_cats,
                default=available_cats,
                format_func=lambda c: CHANGE_LABELS.get(c, c),
            )
        with fcol2:
            min_conf_gc = st.slider(
                "Confianza conjunta mínima:",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
                format="%.2f",
                key="gc_conf_slider",
            )

        df_gc_filt = df_gc[
            df_gc["categoria_cambio"].isin(selected_cats)
            & (df_gc["confianza_conjunta"] >= min_conf_gc)
        ].sort_values("confianza_conjunta", ascending=False)

        st.caption(
            f"Celdas con Grad-CAM precalculado disponibles con los filtros actuales: "
            f"**{len(df_gc_filt)} de {len(df_gc)}**."
        )

        if df_gc_filt.empty:
            st.warning("Ninguna celda cumple los filtros seleccionados. Reduce el umbral de confianza mínima.")
        else:
            tile_options = df_gc_filt["tile_id"].tolist()
            tile_lookup = df_gc_filt.set_index("tile_id")

            def _format_tile_option(tid: str) -> str:
                r = tile_lookup.loc[tid]
                cat_txt = CHANGE_LABELS.get(r["categoria_cambio"], r["categoria_cambio"])
                return (
                    f"{tid} | {cat_txt} | {r['clase_2018']} → {r['clase_2025']} "
                    f"(conf. conj. {r['confianza_conjunta'] * 100:.1f}%)"
                )

            selected_tile = st.selectbox(
                "Selecciona una celda de Tlaxcala para inspeccionar:",
                options=tile_options,
                format_func=_format_tile_option,
            )

            rec = tile_lookup.loc[selected_tile]
            cat_txt = CHANGE_LABELS.get(rec["categoria_cambio"], rec["categoria_cambio"])
            cat_color = CHANGE_COLORS.get(rec["categoria_cambio"], "#1E3A8A")

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_kpi_card(
                    "Predicción 2018 (T1)",
                    str(rec["clase_2018"]),
                    f"Macro: {MACRO_LABELS.get(rec['macro_clase_2018'], rec['macro_clase_2018'])} | Conf: {rec['conf_2018'] * 100:.1f}%",
                    accent=MACRO_COLORS.get(rec["macro_clase_2018"], "#1E3A8A"),
                )
            with m2:
                render_kpi_card(
                    "Predicción 2025 (T2)",
                    str(rec["clase_2025"]),
                    f"Macro: {MACRO_LABELS.get(rec['macro_clase_2025'], rec['macro_clase_2025'])} | Conf: {rec['conf_2025'] * 100:.1f}%",
                    accent=MACRO_COLORS.get(rec["macro_clase_2025"], "#0F766E"),
                )
            with m3:
                render_kpi_card(
                    "Categoría de Cambio",
                    cat_txt,
                    f"Confianza conjunta: {rec['confianza_conjunta'] * 100:.1f}%",
                    accent=cat_color,
                )
            with m4:
                render_kpi_card(
                    "Ubicación Geográfica",
                    f"{rec['centroid_lat']:.4f}, {rec['centroid_lon']:.4f}",
                    f"Celda {selected_tile} | Área: {rec['area_hectares']:.2f} ha",
                    accent="#475569",
                )

            # Resolver rutas orig + cam para 2018 y 2025
            cam_18_path: Path = rec["cam_2018_path"]
            cam_25_path: Path = rec["cam_2025_path"]
            orig_18_path = resolve_asset_path(
                str(rec["gradcam_asset_2018"]).replace("_cam.png", "_orig.png")
            )
            orig_25_path = resolve_asset_path(
                str(rec["gradcam_asset_2025"]).replace("_cam.png", "_orig.png")
            )

            col_2018, col_2025 = st.columns(2, gap="large")

            with col_2018:
                st.markdown(f"#### 📅 Año Base 2018 (T1) — `{rec['clase_2018']}`")
                i18_a, i18_b = st.columns(2)
                with i18_a:
                    if orig_18_path:
                        st.image(str(orig_18_path), caption="Parche Sentinel-2 (2018)", width="stretch")
                    else:
                        st.warning("Parche original 2018 no disponible.")
                with i18_b:
                    st.image(str(cam_18_path), caption="Mapa de calor Grad-CAM (2018)", width="stretch")

                fig_p18 = plot_top3_probabilities(
                    2018,
                    rec["clase_2018"],
                    rec["conf_2018"],
                    rec["top2_2018"],
                    rec["top2_conf_2018"],
                    rec["top3_2018"],
                    rec["top3_conf_2018"],
                    bar_color="#1D4ED8",
                )
                st.plotly_chart(fig_p18, width="stretch", theme=None)

            with col_2025:
                st.markdown(f"#### 📅 Año Actual 2025 (T2) — `{rec['clase_2025']}`")
                i25_a, i25_b = st.columns(2)
                with i25_a:
                    if orig_25_path:
                        st.image(str(orig_25_path), caption="Parche Sentinel-2 (2025)", width="stretch")
                    else:
                        st.warning("Parche original 2025 no disponible.")
                with i25_b:
                    st.image(str(cam_25_path), caption="Mapa de calor Grad-CAM (2025)", width="stretch")

                fig_p25 = plot_top3_probabilities(
                    2025,
                    rec["clase_2025"],
                    rec["conf_2025"],
                    rec["top2_2025"],
                    rec["top2_conf_2025"],
                    rec["top3_2025"],
                    rec["top3_conf_2025"],
                    bar_color="#0F766E",
                )
                st.plotly_chart(fig_p25, width="stretch", theme=None)


# ------------------------------------------------------------------------------
# PESTAÑA 3: ANALÍTICA TERRITORIAL Y DESEMPEÑO DE MODELOS (BIGQUERY EN VIVO)
# ------------------------------------------------------------------------------
with tab3:
    st.markdown("### Analítica Territorial Bitemporal (2018 vs. 2025)")

    ac1, ac2 = st.columns([1.4, 1.6])
    with ac1:
        granularity = st.radio(
            "Nivel de granularidad temática:",
            options=["4 Macro-categorías ecológicas", "10 Clases EuroSAT"],
            horizontal=True,
        )
    with ac2:
        min_conf_tab3 = st.slider(
            "Filtro dinámico de confianza conjunta mínima:",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            format="%.2f",
            key="tab3_conf_slider",
        )

    df_filt = df_changes[df_changes["confianza_conjunta"] >= min_conf_tab3].copy()
    st.caption(
        f"Consultando en vivo BigQuery (`v_deteccion_cambios` y `v_matriz_transicion_hectareas`): "
        f"**{len(df_filt):,} celdas** ({df_filt['area_hectares'].sum():,.2f} ha) cumplen "
        f"confianza conjunta ≥ {min_conf_tab3:.2f}."
    )

    if df_filt.empty:
        st.warning("No hay celdas con ese umbral de confianza conjunta. Reduce el valor del deslizador.")
    else:
        df_bal, mat_ha = compute_balance_and_matrix(df_filt, granularity)

        c_left, c_right = st.columns(2)
        with c_left:
            df_long = df_bal.melt(
                id_vars=["categoria", "etiqueta"],
                value_vars=["ha_2018", "ha_2025"],
                var_name="anio",
                value_name="hectareas",
            )
            df_long["anio"] = df_long["anio"].map({"ha_2018": "2018 (T1)", "ha_2025": "2025 (T2)"})
            fig_comp = px.bar(
                df_long,
                x="etiqueta",
                y="hectareas",
                color="anio",
                barmode="group",
                text_auto=".0f",
                color_discrete_map={"2018 (T1)": "#1E40AF", "2025 (T2)": "#0D9488"},
                title=f"Superficie por Cobertura: 2018 vs. 2025 ({granularity})",
                labels={"etiqueta": "", "hectareas": "Hectáreas (ha)", "anio": "Año"},
            )
            max_ha_bar = float(df_long["hectareas"].max()) if len(df_long) else 1000.0
            fig_comp.update_traces(
                textposition="outside",
                textfont=dict(color="#0F172A", size=10),
                cliponaxis=False,
            )
            apply_plotly_theme(
                fig_comp,
                height=410,
                xaxis_tickangle=-28 if granularity != "4 Macro-categorías ecológicas" else 0,
                yaxis=dict(range=[0, max_ha_bar * 1.18]),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                    font=dict(color="#0F172A", size=11),
                    title_font=dict(color="#0F172A", size=11),
                ),
                margin=dict(l=20, r=20, t=65, b=60),
            )
            st.plotly_chart(fig_comp, width="stretch", theme=None)

        with c_right:
            df_bal_sorted = df_bal.sort_values("delta_ha", ascending=True)
            colors_delta = [
                "#16A34A" if v >= 0 else "#DC2626" for v in df_bal_sorted["delta_ha"]
            ]
            min_d = float(df_bal_sorted["delta_ha"].min()) if len(df_bal_sorted) else -100.0
            max_d = float(df_bal_sorted["delta_ha"].max()) if len(df_bal_sorted) else 100.0
            span_d = max(abs(min_d), abs(max_d), 100.0)
            x_low = min(min_d, 0.0) - span_d * 0.42
            x_high = max(max_d, 0.0) + span_d * 0.42

            fig_delta = go.Figure(
                go.Bar(
                    x=df_bal_sorted["delta_ha"],
                    y=df_bal_sorted["etiqueta"],
                    orientation="h",
                    marker_color=colors_delta,
                    text=[f"{v:+,.1f} ha" for v in df_bal_sorted["delta_ha"]],
                    textposition="outside",
                    textfont=dict(color="#0F172A", size=11),
                    cliponaxis=False,
                )
            )
            fig_delta.add_vline(x=0, line_width=1.6, line_color="#334155")
            apply_plotly_theme(
                fig_delta,
                title="Balance Neto Territorial (Δ ha = ha₂₀₂₅ − ha₂₀₁₈)",
                xaxis=dict(
                    title="Cambio neto en hectáreas (ha)",
                    range=[x_low, x_high],
                    showgrid=True,
                    gridcolor="#E2E8F0",
                ),
                yaxis=dict(title="", automargin=True),
                height=410,
                margin=dict(l=25, r=35, t=60, b=45),
            )
            st.plotly_chart(fig_delta, width="stretch", theme=None)

        # Matriz de transición en hectáreas
        st.markdown(f"#### Matriz de Transición Territorial en Hectáreas ({granularity})")
        y_labels = [MACRO_LABELS.get(c, c) for c in mat_ha.index]
        x_labels = [MACRO_LABELS.get(c, c) for c in mat_ha.columns]
        z_vals = mat_ha.to_numpy(dtype=float)
        text_vals = np.where(z_vals > 0, np.vectorize(lambda v: f"{v:,.0f}")(z_vals), "0")

        fig_hm = go.Figure(
            data=go.Heatmap(
                z=z_vals,
                x=x_labels,
                y=y_labels,
                text=text_vals,
                texttemplate="%{text}",
                textfont={"size": 11 if len(x_labels) == 4 else 9},
                colorscale="YlGnBu",
                hovertemplate=(
                    "<b>2018:</b> %{y}<br>"
                    "<b>2025:</b> %{x}<br>"
                    "<b>Superficie:</b> %{z:,.2f} ha<extra></extra>"
                ),
                colorbar=dict(
                    title=dict(text="Hectáreas", font=dict(color="#0F172A")),
                    tickfont=dict(color="#1E293B"),
                ),
            )
        )
        apply_plotly_theme(
            fig_hm,
            xaxis_title="Cobertura Destino 2025 (T2)",
            yaxis_title="Cobertura Origen 2018 (T1)",
            xaxis_tickangle=-25 if len(x_labels) > 4 else 0,
            yaxis=dict(autorange="reversed", automargin=True),
            height=420 if len(x_labels) == 4 else 560,
            margin=dict(l=25, r=25, t=25, b=50),
        )
        st.plotly_chart(fig_hm, width="stretch", theme=None)

    st.divider()
    st.markdown("### Desempeño Comparativo de Modelos CNN (`ResNet50` vs. `EfficientNet-B0`)")

    # Tabla resumen global y prueba de McNemar
    if not df_global_metrics.empty:
        mc_chi2 = float(df_global_metrics["mcnemar_chi2"].iloc[0])
        mc_pval = float(df_global_metrics["mcnemar_p_value"].iloc[0])
        stat_text = (
            "Empate estadístico (p ≥ 0.05) → se elige **EfficientNet-B0** por eficiencia computacional superior."
            if mc_pval >= 0.05
            else f"Diferencia estadísticamente significativa (p < 0.05) → ganador **{winner_name}**."
        )
        st.success(
            f"**Prueba pareada de McNemar (Test EuroSAT, n = 4,050):** "
            f"χ² = `{mc_chi2:.4f}`, p-valor = `{mc_pval:.4f}`. {stat_text}"
        )

        display_global = pd.DataFrame(
            {
                "Modelo": df_global_metrics["model_name"],
                "Accuracy (%)": (df_global_metrics["accuracy"] * 100).round(2),
                "Precision-macro (%)": (df_global_metrics["precision_score"] * 100).round(2),
                "Recall-macro (%)": (df_global_metrics["recall_score"] * 100).round(2),
                "F1-macro (%)": (df_global_metrics["f1_score"] * 100).round(2),
                "Parámetros": df_global_metrics["num_params"].map(lambda x: f"{int(x):,}"),
                "Peso (MB)": df_global_metrics["model_size_mb"].round(2),
                "Entreno (s)": df_global_metrics["train_time_sec"].round(1),
                "Latencia (ms/img)": df_global_metrics["inference_ms_per_img"].round(3),
                "Ganador": df_global_metrics["is_winner"].map(lambda w: "🏆 Sí" if w else "No"),
            }
        )
        st.dataframe(display_global, width="stretch", hide_index=True)

    # Gráfica F1 por clase + Matriz de confusión interactiva
    df_per_class = df_metrics[df_metrics["class_name"] != "GLOBAL"].copy()
    mc1, mc2 = st.columns([1.15, 1.0])

    with mc1:
        if not df_per_class.empty:
            df_per_class["f1_pct"] = df_per_class["f1_score"] * 100.0
            fig_f1 = px.bar(
                df_per_class,
                x="class_name",
                y="f1_pct",
                color="model_name",
                barmode="group",
                color_discrete_map={"resnet50": "#3B82F6", "efficientnet_b0": "#059669"},
                title="F1-Score por Clase en Conjunto de Prueba (4,050 imgs)",
                labels={"class_name": "", "f1_pct": "F1-Score (%)", "model_name": "Arquitectura"},
            )
            fig_f1.update_traces(cliponaxis=False)
            apply_plotly_theme(
                fig_f1,
                yaxis=dict(range=[94, 100.8]),
                xaxis_tickangle=-30,
                height=445,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                    font=dict(color="#0F172A", size=11),
                    title_font=dict(color="#0F172A", size=11),
                ),
                margin=dict(l=20, r=20, t=65, b=65),
            )
            st.plotly_chart(fig_f1, width="stretch", theme=None)

    with mc2:
        if not df_cm.empty:
            cm_models = sorted(df_cm["model_name"].unique().tolist())
            default_idx = cm_models.index(winner_name) if winner_name in cm_models else 0
            selected_cm_model = st.selectbox(
                "Matriz de confusión normalizada (% por fila) — Modelo:",
                options=cm_models,
                index=default_idx,
            )
            sub_cm = df_cm[df_cm["model_name"] == selected_cm_model]
            cm_piv = pd.pivot_table(
                sub_cm,
                index="true_label",
                columns="pred_label",
                values="pct_fila",
                aggfunc="sum",
                fill_value=0.0,
            ).reindex(index=EUROSAT_CLASSES, columns=EUROSAT_CLASSES, fill_value=0.0)

            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm_piv.to_numpy(dtype=float),
                    x=EUROSAT_CLASSES,
                    y=EUROSAT_CLASSES,
                    text=np.vectorize(lambda v: f"{v:.1f}" if v >= 0.5 else "")(cm_piv.to_numpy(dtype=float)),
                    texttemplate="%{text}",
                    textfont={"size": 8.5},
                    colorscale="Blues",
                    zmin=0,
                    zmax=100,
                    hovertemplate="<b>Real:</b> %{y}<br><b>Pred:</b> %{x}<br><b>%:</b> %{z:.2f}%<extra></extra>",
                    colorbar=dict(
                        title=dict(text="% Fila", font=dict(color="#0F172A")),
                        tickfont=dict(color="#1E293B"),
                    ),
                )
            )
            apply_plotly_theme(
                fig_cm,
                xaxis_title="Clase Predicha",
                yaxis_title="Clase Real",
                xaxis_tickangle=-35,
                yaxis=dict(autorange="reversed", automargin=True),
                height=405,
                margin=dict(l=20, r=20, t=20, b=55),
            )
            st.plotly_chart(fig_cm, width="stretch", theme=None)

    st.divider()
    st.markdown("### Tabla Filtrable de Alertas y Cambios Estructurales Prioritarios")

    st.caption(
        f"Vista oficial `v_alertas_alta_confianza` (cambio macro + conf. ≥ 80%): **{len(df_alerts_80)} registros**. "
        "Utiliza los filtros siguientes para explorar y exportar los cambios estructurales (`cambio_macro = TRUE`) "
        "desde BigQuery Sandbox."
    )

    df_struct = df_changes[df_changes["cambio_macro"] == True].copy()  # noqa: E712
    priority_map = {
        "Perdida_Forestal": 1,
        "Expansion_Urbana_Industrial": 2,
        "Recuperacion_Forestal": 3,
        "Otra_Transicion": 4,
    }
    df_struct["prioridad_ambiental"] = df_struct["categoria_cambio"].map(
        lambda c: priority_map.get(c, 5)
    )
    df_struct = df_struct.sort_values(
        ["prioridad_ambiental", "confianza_conjunta"], ascending=[True, False]
    )

    tcol1, tcol2 = st.columns([2.0, 1.2])
    with tcol1:
        struct_cats = sorted(df_struct["categoria_cambio"].unique().tolist())
        sel_struct_cats = st.multiselect(
            "Categorías de cambio estructural:",
            options=struct_cats,
            default=struct_cats,
            format_func=lambda c: CHANGE_LABELS.get(c, c),
            key="alerts_cat_filter",
        )
    with tcol2:
        alerts_min_conf = st.slider(
            "Confianza conjunta mínima (tabla):",
            min_value=0.0,
            max_value=1.0,
            value=min_conf_tab3,
            step=0.05,
            format="%.2f",
            key="alerts_conf_slider",
        )

    df_table = df_struct[
        df_struct["categoria_cambio"].isin(sel_struct_cats)
        & (df_struct["confianza_conjunta"] >= alerts_min_conf)
    ][
        [
            "tile_id",
            "categoria_cambio",
            "clase_2018",
            "conf_2018",
            "clase_2025",
            "conf_2025",
            "confianza_conjunta",
            "macro_clase_2018",
            "macro_clase_2025",
            "area_hectares",
            "centroid_lat",
            "centroid_lon",
        ]
    ].copy()

    st.dataframe(
        df_table.rename(
            columns={
                "tile_id": "Celda",
                "categoria_cambio": "Categoría de Cambio",
                "clase_2018": "Clase 2018",
                "conf_2018": "Conf. 2018",
                "clase_2025": "Clase 2025",
                "conf_2025": "Conf. 2025",
                "confianza_conjunta": "Conf. Conjunta",
                "macro_clase_2018": "Macro 2018",
                "macro_clase_2025": "Macro 2025",
                "area_hectares": "Área (ha)",
                "centroid_lat": "Latitud",
                "centroid_lon": "Longitud",
            }
        ),
        width="stretch",
        hide_index=True,
        height=340,
    )

    csv_bytes = df_table.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label=f"⬇️ Exportar tabla filtrada a CSV ({len(df_table):,} celdas)",
        data=csv_bytes,
        file_name="alertas_cambios_tlaxcala_2018_2025.csv",
        mime="text/csv",
    )


# ------------------------------------------------------------------------------
# PESTAÑA 4: EDA Y GOBERNANZA DEL DATASET (BIGQUERY `v_eda_clases`)
# ------------------------------------------------------------------------------
with tab4:
    st.markdown("### EDA y Gobernanza del Dataset EuroSAT RGB (BigQuery `v_eda_clases`)")
    st.caption(
        "Auditoría en vivo sobre la capa Silver de Google BigQuery Sandbox "
        "(`landcover_tlaxcala.v_eda_clases`): balance de clases, partición estratificada "
        "70/15/15 (`seed = 42`), integridad de archivos, unicidad MD5 y perfil radiométrico RGB."
    )

    if df_eda.empty:
        st.warning("La vista `v_eda_clases` no devolvió registros.")
    else:
        total_imgs = int(df_eda["total_imagenes"].sum())
        n_classes = int(df_eda["label"].nunique())
        total_valid = int(df_eda["n_validas"].sum())
        pct_valid = (total_valid / total_imgs * 100.0) if total_imgs else 0.0
        total_md5_dups = int(df_eda["duplicados_md5_en_clase"].sum())
        total_md5_unique = int(df_eda["hashes_md5_unicos"].sum())
        n_train_tot = int(df_eda["n_train"].sum())
        n_val_tot = int(df_eda["n_val"].sum())
        n_test_tot = int(df_eda["n_test"].sum())

        e1, e2, e3, e4 = st.columns(4)
        with e1:
            render_kpi_card(
                "Total Imágenes EuroSAT",
                f"{total_imgs:,}",
                f"Train: {n_train_tot:,} | Val: {n_val_tot:,} | Test: {n_test_tot:,}",
                accent="#1E3A8A",
            )
        with e2:
            render_kpi_card(
                "Clases LULC Cubiertas",
                f"{n_classes}",
                "Rango: 2,000 a 3,000 imágenes por clase (64×64 px)",
                accent="#0F766E",
            )
        with e3:
            render_kpi_card(
                "Duplicados MD5 en Clase",
                f"{total_md5_dups:,}",
                f"{total_md5_unique:,} firmas criptográficas MD5 únicas",
                accent="#7C3AED",
            )
        with e4:
            render_kpi_card(
                "Integridad de Imágenes",
                f"{pct_valid:.1f}%",
                f"{total_valid:,} / {total_imgs:,} válidas (0 corruptas)",
                accent="#16A34A",
            )

        eda_left, eda_right = st.columns(2)

        with eda_left:
            df_splits = df_eda.sort_values("total_imagenes", ascending=True).copy()
            fig_splits = go.Figure()
            fig_splits.add_trace(
                go.Bar(
                    name="Train (70%)",
                    y=df_splits["label"],
                    x=df_splits["n_train"],
                    orientation="h",
                    marker_color="#1D4ED8",
                    hovertemplate="<b>%{y}</b><br>Train: %{x:,} imgs<extra></extra>",
                )
            )
            fig_splits.add_trace(
                go.Bar(
                    name="Val (15%)",
                    y=df_splits["label"],
                    x=df_splits["n_val"],
                    orientation="h",
                    marker_color="#0D9488",
                    hovertemplate="<b>%{y}</b><br>Val: %{x:,} imgs<extra></extra>",
                )
            )
            fig_splits.add_trace(
                go.Bar(
                    name="Test (15%)",
                    y=df_splits["label"],
                    x=df_splits["n_test"],
                    orientation="h",
                    marker_color="#F59E0B",
                    text=[f" {int(t):,}" for t in df_splits["total_imagenes"]],
                    textposition="outside",
                    textfont=dict(color="#0F172A", size=11),
                    cliponaxis=False,
                    hovertemplate="<b>%{y}</b><br>Test: %{x:,} imgs<extra></extra>",
                )
            )
            max_cls_tot = int(df_splits["total_imagenes"].max()) if len(df_splits) else 3000
            apply_plotly_theme(
                fig_splits,
                barmode="stack",
                title="Partición Estratificada (Train / Val / Test) por Clase",
                xaxis=dict(title="Número de imágenes", range=[0, max_cls_tot * 1.18]),
                yaxis=dict(title="", automargin=True),
                height=440,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                    font=dict(color="#0F172A", size=11),
                ),
                margin=dict(l=20, r=35, t=65, b=45),
            )
            st.plotly_chart(fig_splits, width="stretch", theme=None)

        with eda_right:
            df_rgb = df_eda.sort_values("brightness_mean", ascending=False).copy()
            fig_rgb = go.Figure()
            fig_rgb.add_trace(
                go.Bar(
                    name="Canal R (Rojo)",
                    x=df_rgb["label"],
                    y=df_rgb["mean_r"],
                    marker_color="#DC2626",
                    hovertemplate="<b>%{x}</b><br>Media R: %{y:.2f}<extra></extra>",
                )
            )
            fig_rgb.add_trace(
                go.Bar(
                    name="Canal G (Verde)",
                    x=df_rgb["label"],
                    y=df_rgb["mean_g"],
                    marker_color="#16A34A",
                    hovertemplate="<b>%{x}</b><br>Media G: %{y:.2f}<extra></extra>",
                )
            )
            fig_rgb.add_trace(
                go.Bar(
                    name="Canal B (Azul)",
                    x=df_rgb["label"],
                    y=df_rgb["mean_b"],
                    marker_color="#2563EB",
                    hovertemplate="<b>%{x}</b><br>Media B: %{y:.2f}<extra></extra>",
                )
            )
            max_rgb = float(df_rgb[["mean_r", "mean_g", "mean_b"]].max().max()) if len(df_rgb) else 160.0
            apply_plotly_theme(
                fig_rgb,
                barmode="group",
                title="Perfil Radiométrico Medio RGB por Clase (0–255)",
                xaxis=dict(title="", tickangle=-30, automargin=True),
                yaxis=dict(title="Intensidad media RGB (uint8)", range=[0, max(165.0, max_rgb * 1.18)]),
                height=440,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                    font=dict(color="#0F172A", size=11),
                ),
                margin=dict(l=20, r=20, t=65, b=65),
            )
            st.plotly_chart(fig_rgb, width="stretch", theme=None)

        st.markdown("#### Tabla Resumen de Gobernanza y Estadísticas Radiométricas (`v_eda_clases`)")
        df_eda_display = df_eda[
            [
                "label_id",
                "label",
                "total_imagenes",
                "pct_dataset",
                "n_train",
                "n_val",
                "n_test",
                "n_validas",
                "hashes_md5_unicos",
                "duplicados_md5_en_clase",
                "mean_r",
                "mean_g",
                "mean_b",
                "avg_std_r",
                "avg_std_g",
                "avg_std_b",
                "brightness_mean",
                "avg_file_size_bytes",
            ]
        ].rename(
            columns={
                "label_id": "ID",
                "label": "Clase EuroSAT",
                "total_imagenes": "Total",
                "pct_dataset": "% Dataset",
                "n_train": "Train",
                "n_val": "Val",
                "n_test": "Test",
                "n_validas": "Válidas",
                "hashes_md5_unicos": "MD5 Únicos",
                "duplicados_md5_en_clase": "Dup. MD5",
                "mean_r": "Media R",
                "mean_g": "Media G",
                "mean_b": "Media B",
                "avg_std_r": "Std R",
                "avg_std_g": "Std G",
                "avg_std_b": "Std B",
                "brightness_mean": "Brillo Medio",
                "avg_file_size_bytes": "Peso Medio (B)",
            }
        )
        st.dataframe(df_eda_display, width="stretch", hide_index=True)

        csv_eda_bytes = df_eda.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label=f"⬇️ Exportar resumen EDA y gobernanza a CSV ({len(df_eda)} clases)",
            data=csv_eda_bytes,
            file_name="eda_gobernanza_eurosat_bigquery.csv",
            mime="text/csv",
            key="download_eda_csv",
        )
