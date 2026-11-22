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

# Load and inject custom design system CSS
def load_css():
    css_file = CSS_DIR / "style.css"
    if css_file.exists():
        with open(css_file, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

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
        <div style="padding: 0.4rem 0.2rem 0.9rem 0.2rem;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 1.85rem;">🐾</span>
                <div>
                    <h2 style="margin: 0; font-size: 1.35rem; font-weight: 800; letter-spacing: -0.02em;">
                        WILD<span style="color: #2ECC71;">LENS</span>
                    </h2>
                    <div style="font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.08em; color: #74C69D;">
                        Conservation Intelligence
                    </div>
                </div>
            </div>
            <div style="margin-top: 0.6rem;">
                <span class="wl-badge-pill wl-badge-serengeti">Serengeti S1–11</span>
                <span class="wl-badge-pill wl-badge-emerald">PyTorch 2.15</span>
            </div>
        </div>
        <hr style="margin: 0 0 0.8rem 0;">
        """,
        unsafe_allow_html=True
    )
    
    # Navigation Modules
    st.markdown("<div style='font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.06em; color: #6C8275; margin-bottom: 0.35rem;'><b>Navigation Modules</b></div>", unsafe_allow_html=True)
    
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
        label_visibility="collapsed"
    )
    
    st.markdown("<hr style='margin: 1.0rem 0 0.6rem 0;'>", unsafe_allow_html=True)
    
    # Dataset Provenance & Scope Filter
    st.markdown("<div style='font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.06em; color: #6C8275; margin-bottom: 0.35rem;'><b>Research Dataset</b></div>", unsafe_allow_html=True)
    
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
        <div style="margin-top: 1.2rem; padding: 0.75rem; background: #0E1612; border-radius: 8px; border: 1px solid rgba(82, 183, 136, 0.15); font-size: 0.74rem; color: #6C8275; line-height: 1.6;">
            <div><b>Serengeti Records:</b> {total_recs:,}</div>
            <div><b>Active Sample:</b> {len(st.session_state['serengeti_sample_df']):,} records</div>
            <div><b>Live Uploads:</b> {live_count} records</div>
            <div style="margin-top: 0.25rem; color: #52B788;">🔒 Zero Fabricated Predictions</div>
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
