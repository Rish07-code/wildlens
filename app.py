"""
WILDLENS – AI-Powered Wildlife Census & Conservation Intelligence
Master Application Controller & Snapshot Serengeti Research Interface
"""
from pathlib import Path
import streamlit as st
import pandas as pd

from core.config import BASE_DIR, CSS_DIR, SERENGETI_CORE_SITES
from data.loaders.serengeti_loader import load_serengeti_sample, load_serengeti_summary
from views.overview import render_overview_view
from views.image_analysis import render_image_analysis_view
from views.species_explorer import render_species_explorer_view
from views.census_analytics import render_census_analytics_view
from views.model_performance import render_model_performance_view
from views.wildlife_trends import render_wildlife_trends_view
from views.reports import render_reports_view

# Streamlit Page Setup
st.set_page_config(
    page_title="WILDLENS – Serengeti Wildlife Conservation Intelligence",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Session State Theme Initialization (runs before CSS injection)
if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "dark"

if "_dark_mode_toggle" not in st.session_state:
    st.session_state["_dark_mode_toggle"] = (st.session_state["theme_mode"] == "dark")


def _on_theme_toggle_change():
    """Synchronizes sidebar theme toggle with persistent session_state['theme_mode']."""
    st.session_state["theme_mode"] = "dark" if st.session_state.get("_dark_mode_toggle", True) else "light"


LIGHT_MODE_CSS_OVERRIDES = """
:root {
    color-scheme: light;
    --bg-main: #F4F7F5;
    --bg-sidebar: #EAF0EC;
    --bg-card: #FFFFFF;
    --bg-card-hover: #F8FBF9;
    --bg-card-elevated: #E1EDE6;
    --bg-inset: #EEF4F0;
    --bg-hero: linear-gradient(135deg, #FFFFFF 0%, #E7F3EC 100%);
    --bg-input: #FFFFFF;
    --bg-tabs: #E6EEE9;
    --bg-button: #FFFFFF;
    --bg-button-hover: #E8F4ED;
    --text-button: #112118;
    --bg-callout-info: #E9F5EE;
    --bg-callout-warning: #FEF7E6;
    --text-callout-warning: #5A3E08;
    --border-warning-divider: rgba(154, 103, 0, 0.22);
    --border-subtle: rgba(27, 94, 58, 0.16);
    --border-accent: rgba(25, 135, 84, 0.38);
    --text-primary: #112118;
    --text-secondary: #3D5748;
    --text-muted: #5C7566;
    --accent-emerald: #198754;
    --accent-sage: #2D6A4F;
    --accent-mint: #1E7A52;
    --accent-gold: #9A6700;
    --accent-coral: #D95D39;
    --accent-crimson: #C92A2A;
    --badge-emerald-bg: rgba(25, 135, 84, 0.12);
    --badge-emerald-text: #146C43;
    --badge-emerald-border: rgba(25, 135, 84, 0.30);
    --badge-serengeti-bg: rgba(180, 118, 12, 0.14);
    --badge-serengeti-text: #8A5600;
    --badge-serengeti-border: rgba(180, 118, 12, 0.32);
    --badge-live-bg: rgba(45, 106, 79, 0.12);
    --badge-live-text: #1B4332;
    --badge-live-border: rgba(45, 106, 79, 0.30);
    --primary-btn-bg: linear-gradient(135deg, #198754 0%, #157347 100%);
    --primary-btn-hover: linear-gradient(135deg, #1E9E63 0%, #198754 100%);
    --primary-btn-text: #FFFFFF;
    --code-bg: #E6F0EA;
    --code-text: #14532D;
    --pre-bg: #F0F5F2;
    --shadow-card: 0 2px 10px rgba(17, 33, 24, 0.06);
    --shadow-metric: 0 2px 8px rgba(17, 33, 24, 0.05);
    --shadow-hero: 0 4px 16px rgba(17, 33, 24, 0.07);
}

/* Light-mode native Streamlit widget & dataframe adaptations */
[data-testid="stMetricDelta"] {
    background-color: rgba(25, 135, 84, 0.12) !important;
    color: #146C43 !important;
    border-radius: 999px !important;
    padding: 2px 8px !important;
}

[data-testid="stMetricDelta"] > div,
[data-testid="stMetricDelta"] span,
[data-testid="stMetricDelta"] svg {
    color: #146C43 !important;
    fill: #146C43 !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-md) !important;
    overflow: hidden !important;
    background: #FFFFFF !important;
}

[data-testid="stDataFrame"] canvas {
    filter: invert(0.93) hue-rotate(180deg) saturate(1.1) contrast(0.98) !important;
}

[data-testid="stDataFrame"] [data-testid="stElementToolbar"] {
    background: rgba(255, 255, 255, 0.94) !important;
    border: 1px solid var(--border-subtle) !important;
    color: #112118 !important;
}

[data-testid="stDataFrame"] [data-testid="stElementToolbar"] button,
[data-testid="stDataFrame"] [data-testid="stElementToolbar"] svg {
    color: #112118 !important;
    fill: currentColor !important;
}

/* Light-mode toggle track & thumb readability (Streamlit 1.67 react-aria-Switch + BaseWeb) */
[data-testid="stCheckbox"] label[data-baseweb="checkbox"] > div:first-child,
[data-testid="stCheckbox"] div:has(> [data-testid="stWidgetLabel"]) > div:first-child {
    border: 1.5px solid rgba(27, 94, 58, 0.45) !important;
    background-color: #C5D3CA !important;
}

[data-testid="stCheckbox"] div:has(> [data-testid="stWidgetLabel"]) > div:first-child > div {
    background-color: #FFFFFF !important;
    box-shadow: 0 1px 3px rgba(17, 33, 24, 0.30) !important;
}

[data-testid="stCheckbox"][data-selected="true"] div:has(> [data-testid="stWidgetLabel"]) > div:first-child,
[data-testid="stCheckbox"] label[data-selected="true"] div:has(> [data-testid="stWidgetLabel"]) > div:first-child,
[data-testid="stCheckbox"]:has(input:checked) div:has(> [data-testid="stWidgetLabel"]) > div:first-child,
[data-testid="stCheckbox"] input:checked + div {
    background-color: #198754 !important;
    border-color: #198754 !important;
}

/* Light-mode alerts (st.success, st.info, st.warning, st.error) */
[data-testid="stAlert"] > div,
[data-testid="stAlertContainer"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-md) !important;
}

[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] em {
    color: #112118 !important;
}

[data-testid="stAlert"] [data-testid="stAlertContentInfo"] {
    background-color: #E7F3FA !important;
    border-radius: var(--radius-md) !important;
}

[data-testid="stAlert"] [data-testid="stAlertContentSuccess"] {
    background-color: #E7F6EC !important;
    border-radius: var(--radius-md) !important;
}

[data-testid="stAlert"] [data-testid="stAlertContentWarning"] {
    background-color: #FEF7E6 !important;
    border-radius: var(--radius-md) !important;
}

[data-testid="stAlert"] [data-testid="stAlertContentError"] {
    background-color: #FDECEC !important;
    border-radius: var(--radius-md) !important;
}

/* Light-mode radio circle (Streamlit 1.67 react-aria + legacy BaseWeb) */
[data-testid="stRadio"] div[role="radiogroup"] label > div:first-child,
[data-testid="stRadioOption"] > div > div:first-child {
    background-color: #FFFFFF !important;
    border: 2px solid rgba(27, 94, 58, 0.45) !important;
}

[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) > div:first-child,
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child,
label[data-selected="true"] [data-testid="stRadioOption"] > div > div:first-child {
    background-color: #198754 !important;
    border-color: #198754 !important;
}

[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div,
label[data-selected="true"] [data-testid="stRadioOption"] > div > div:first-child > div {
    background-color: #FFFFFF !important;
}

/* Light-mode Plotly chart frame */
[data-testid="stPlotlyChart"] {
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    overflow: hidden;
    box-shadow: var(--shadow-card);
}
"""


# Load and inject custom design system CSS synchronized with active theme
def load_css():
    css_file = CSS_DIR / "style.css"
    css_parts = []
    if css_file.exists():
        with open(css_file, "r", encoding="utf-8") as f:
            css_parts.append(f.read())
    if st.session_state.get("theme_mode", "dark") == "light":
        css_parts.append(LIGHT_MODE_CSS_OVERRIDES)
    if css_parts:
        st.markdown(f"<style>{''.join(css_parts)}</style>", unsafe_allow_html=True)


load_css()

# Session State & Dataset Initialization
if "serengeti_sample_df" not in st.session_state:
    st.session_state["serengeti_sample_df"] = load_serengeti_sample()

if "serengeti_summary" not in st.session_state:
    st.session_state["serengeti_summary"] = load_serengeti_summary()

if "live_user_records" not in st.session_state:
    st.session_state["live_user_records"] = []

# ==============================================================================
# SIDEBAR NAVIGATION & TELEMETRY CONTROLLER
# ==============================================================================
with st.sidebar:
    # Brand Identity
    st.markdown(
        """
        <div style="padding: 0.4rem 0.2rem 0.7rem 0.2rem;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 1.85rem;">🐾</span>
                <div>
                    <h2 style="margin: 0; font-size: 1.35rem; font-weight: 800; letter-spacing: -0.02em;">
                        WILD<span style="color: var(--accent-emerald);">LENS</span>
                    </h2>
                    <div style="font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--accent-mint);">
                        Conservation Intelligence
                    </div>
                </div>
            </div>
            <div style="margin-top: 0.6rem;">
                <span class="wl-badge-pill wl-badge-serengeti">Serengeti S1–11</span>
                <span class="wl-badge-pill wl-badge-emerald">PyTorch 2.15</span>
            </div>
        </div>
        <hr style="margin: 0 0 0.7rem 0;">
        """,
        unsafe_allow_html=True
    )

    # Theme Mode Switcher (Persistent in Session State)
    is_dark_theme = st.session_state.get("theme_mode", "dark") == "dark"
    theme_badge_cls = "wl-badge-emerald" if is_dark_theme else "wl-badge-serengeti"
    theme_badge_txt = "🌙 Dark Mode" if is_dark_theme else "☀️ Light Mode"
    st.markdown(
        f"""
        <div class="wl-theme-panel">
            <div class="wl-theme-header">
                <span class="wl-sidebar-section-label" style="margin-bottom: 0;">Appearance</span>
                <span class="wl-badge-pill {theme_badge_cls}" style="margin-bottom: 0; font-size: 0.66rem; padding: 2px 8px;">{theme_badge_txt}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.toggle(
        "Dark Mode",
        key="_dark_mode_toggle",
        on_change=_on_theme_toggle_change,
        help="Toggle between Light Mode and Dark Mode across all dashboard pages, charts, and tables."
    )
    st.markdown("<hr style='margin: 0.6rem 0 0.7rem 0;'>", unsafe_allow_html=True)

    # Navigation Modules
    st.markdown("<div class='wl-sidebar-section-label'>Navigation Modules</div>", unsafe_allow_html=True)
    
    nav_selection = st.radio(
        label="Select Navigation Page",
        options=[
            "🌐 Overview Dashboard",
            "📸 Wildlife Image Analysis",
            "🐾 Species Explorer",
            "📊 Census Analytics",
            "🎯 Model Performance",
            "📈 Wildlife Trends",
            "📑 Conservation Reports"
        ],
        index=0,
        key="wl_nav_selection",
        label_visibility="collapsed"
    )
    
    st.markdown("<hr style='margin: 1.0rem 0 0.6rem 0;'>", unsafe_allow_html=True)
    
    # Dataset Provenance & Scope Filter
    st.markdown("<div class='wl-sidebar-section-label'>Research Dataset</div>", unsafe_allow_html=True)
    
    dataset_choice = st.selectbox(
        "Active Research Dataset",
        options=[
            "Snapshot Serengeti (Seasons 1–11)",
            "Live Session Uploads Only"
        ],
        index=0,
        label_visibility="collapsed"
    )
    
    # Season & Split Filter (For Serengeti)
    if dataset_choice == "Snapshot Serengeti (Seasons 1–11)":
        selected_split = st.selectbox(
            "Benchmark Split (Leakage Prevention)",
            options=["All (Train + Val + Holdout)", "Train", "Val"],
            index=0
        )
        
        selected_season = st.selectbox(
            "Filter Survey Season",
            options=["All Seasons (S1–S11)", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "SER_S11"],
            index=0
        )
    else:
        selected_split = "All (Train + Val + Holdout)"
        selected_season = "All Seasons (S1–S11)"

    # Telemetry Status Footer in Sidebar
    total_recs = st.session_state["serengeti_summary"].get("total_records", 2688077)
    live_count = len(st.session_state["live_user_records"])
    
    st.markdown(
        f"""
        <div style="margin-top: 1.2rem; padding: 0.75rem; background: var(--bg-inset); border-radius: 8px; border: 1px solid var(--border-subtle); font-size: 0.74rem; color: var(--text-muted); line-height: 1.6;">
            <div><b>Serengeti Records:</b> {total_recs:,}</div>
            <div><b>Active Sample:</b> {len(st.session_state['serengeti_sample_df']):,} records</div>
            <div><b>Live Uploads:</b> {live_count} records</div>
            <div style="margin-top: 0.25rem; color: var(--accent-sage);">🔒 Zero Fabricated Predictions</div>
        </div>
        """,
        unsafe_allow_html=True
    )

# ==============================================================================
# DATASET FILTERING ENGINE
# ==============================================================================
if dataset_choice == "Live Session Uploads Only":
    if st.session_state["live_user_records"]:
        active_df = pd.DataFrame(st.session_state["live_user_records"])
    else:
        active_df = pd.DataFrame(columns=["record_id", "station_id", "species", "date", "confidence", "is_empty"])
else:
    active_df = st.session_state["serengeti_sample_df"].copy()
    if selected_split in ["Train", "Val"]:
        active_df = active_df[active_df["split"] == selected_split]
    if selected_season != "All Seasons (S1–S11)":
        active_df = active_df[active_df["season"] == selected_season]
        
    # Append any live user uploads to active dataset
    if st.session_state["live_user_records"]:
        live_df = pd.DataFrame(st.session_state["live_user_records"])
        active_df = pd.concat([active_df, live_df], ignore_index=True)

# ==============================================================================
# VIEW ROUTER
# ==============================================================================
if nav_selection == "🌐 Overview Dashboard":
    render_overview_view(active_df)

elif nav_selection == "📸 Wildlife Image Analysis":
    render_image_analysis_view()

elif nav_selection == "🐾 Species Explorer":
    render_species_explorer_view(active_df)

elif nav_selection == "📊 Census Analytics":
    render_census_analytics_view(active_df)

elif nav_selection == "🎯 Model Performance":
    render_model_performance_view()

elif nav_selection == "📈 Wildlife Trends":
    render_wildlife_trends_view(active_df)

elif nav_selection == "📑 Conservation Reports":
    render_reports_view(active_df)
