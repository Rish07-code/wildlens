"""
WILDLENS - View 6: Wildlife Trends & Environmental Correlates
Snapshot Serengeti Multi-Season Temporal Dynamics:
- The Great Migration: Seasonal Wildebeest & Zebra Detection Waves across S1–S11
- Diel Time-of-Day Dynamics across Carnivore and Herbivore Guilds
- Pastoralist Livestock Incursions & Human Activity Surveillance
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from core.config import THEME_COLORS, get_plotly_layout, SPECIES_REGISTRY
from data.loaders.serengeti_loader import load_serengeti_sample, load_serengeti_summary


def render_wildlife_trends_view(df: pd.DataFrame):
    """Renders the Wildlife Trends & Ecological Dynamics module."""
    
    st.markdown(
        """
        <div class="wl-hero-banner">
            <span class="wl-badge-pill wl-badge-serengeti">Macro-Ecological Dynamics • Seasons 1–11</span>
            <h1 style="margin: 0.2rem 0 0.4rem 0; font-size: 2.1rem; font-weight: 800;">
                Serengeti Wildlife <span style="color: #2ECC71;">Trends & Migration Waves</span>
            </h1>
            <p style="margin: 0; color: #A3B8AC; font-size: 0.94rem;">
                Tracking the Great Migration of ungulates, multi-season carnivore occupancy,
                and pastoralist cattle incursions across protected boundaries.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Trend Analysis Target Selector
    c_f1, c_f2 = st.columns([1.6, 1.4])
    with c_f1:
        target_species = st.multiselect(
            "Select Fauna for Temporal Tracking",
            options=list(SPECIES_REGISTRY.keys()),
            default=["Blue Wildebeest", "Plains Zebra", "Lion (Panthera leo)", "Cheetah"]
        )
    with c_f2:
        view_mode = st.radio("Temporal View Mode", ["Monthly Seasonality", "Survey Seasons (S1–S11)"], horizontal=True)

    st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)
    
    # Multi-Season Detection Trends
    st.markdown("### 📈 Seasonal Trajectories & The Great Migration")
    st.caption("Empirical detection frequency reflecting rainfall, forage availability, and migratory movement.")
    
    sample_df = load_serengeti_sample()
    if not sample_df.empty and target_species:
        filtered_df = sample_df[sample_df["species"].isin(target_species)].copy()
        
        if view_mode == "Monthly Seasonality":
            group_col = "month_name"
            trend_summary = filtered_df.groupby(["month", "month_name", "species"]).size().reset_index(name="Captures")
            trend_summary = trend_summary.sort_values("month")
            x_col = "month_name"
            x_title = "Calendar Month"
        else:
            trend_summary = filtered_df.groupby(["season", "species"]).size().reset_index(name="Captures")
            # Sort seasons numerically
            trend_summary["season_num"] = trend_summary["season"].apply(
                lambda s: int(s.replace("SER_S", "").replace("S", "")) if any(char.isdigit() for char in s) else 99
            )
            trend_summary = trend_summary.sort_values("season_num")
            x_col = "season"
            x_title = "Snapshot Serengeti Season"
            
        fig_trend = px.line(
            trend_summary,
            x=x_col,
            y="Captures",
            color="species",
            markers=True,
            color_discrete_sequence=get_plotly_layout()["colorway"]
        )
        layout_trend = get_plotly_layout("Species Detection Trends Across Survey Timeline", height=370)
        layout_trend["xaxis"]["title"] = x_title
        layout_trend["yaxis"]["title"] = "Independent Detections"
        fig_trend.update_layout(**layout_trend)
        fig_trend.update_traces(line=dict(width=2.5), marker=dict(size=7))
        st.plotly_chart(fig_trend, use_container_width=True)
    else:
        st.info("Please select at least one species to display temporal trajectories.")

    # Two-Column Section: Diel Hour Partitioning & Anthropogenic Surveillance
    col_diel, col_anth = st.columns(2)
    
    with col_diel:
        st.markdown("### ⏰ Diel Activity by Guild (24-Hour Cycle)")
        st.caption("Temporal partitioning: Diurnal ungulates vs. nocturnal apex predators.")
        
        diel_df = sample_df[sample_df["species"].isin(["Blue Wildebeest", "Lion (Panthera leo)", "Cheetah", "Spotted Hyena"])].copy()
        if not diel_df.empty:
            diel_summary = diel_df.groupby(["hour", "species"]).size().reset_index(name="Detections")
            fig_diel = px.line(
                diel_summary,
                x="hour",
                y="Detections",
                color="species",
                markers=True,
                color_discrete_sequence=["#2ECC71", "#E76F51", "#E9C46A", "#74C69D"]
            )
            layout_diel = get_plotly_layout("24-Hour Diel Activity Profile", height=320)
            layout_diel["xaxis"]["title"] = "Hour of Day (00:00 - 23:00)"
            layout_diel["xaxis"]["dtick"] = 3
            fig_diel.update_layout(**layout_diel)
            st.plotly_chart(fig_diel, use_container_width=True)

    with col_anth:
        st.markdown("### 🚨 Anthropogenic & Pastoralist Surveillance")
        st.caption("Monitoring cattle incursions and human presence across boundary camera stations.")
        
        anth_df = sample_df[sample_df["species"].isin(["Human Presence", "Domestic Cattle (Incursion)", "human", "cattle"])].copy()
        if not anth_df.empty:
            anth_by_site = anth_df.groupby("site").size().head(8).reset_index(name="Events")
            fig_anth = px.bar(
                anth_by_site,
                x="site",
                y="Events",
                color="Events",
                color_continuous_scale=["#1B4D36", "#E63946"]
            )
            layout_anth = get_plotly_layout("Human/Cattle Triggers by Camera Site", height=320)
            layout_anth["xaxis"]["title"] = "Camera Station"
            fig_anth.update_layout(**layout_anth)
            fig_anth.update_coloraxes(showscale=False)
            st.plotly_chart(fig_anth, use_container_width=True)
        else:
            st.markdown(
                """
                <div class="wl-card" style="border-left: 4px solid #52B788;">
                    <h4 style="color: #52B788; margin: 0 0 0.4rem 0;">Perimeter Containment Normal</h4>
                    <p style="color: #A3B8AC; font-size: 0.86rem; margin: 0;">
                        No unauthorized pastoralist cattle incursions detected in the active filter selection.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
