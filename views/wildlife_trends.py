"""
WILDLENS - View 6: Wildlife Trends & Environmental Correlates
Snapshot Serengeti Multi-Season Temporal Dynamics:
- Seasonal Detection Patterns & Herbivore Movement Waves across S1–S11
- Diel Time-of-Day Dynamics across Carnivore and Herbivore Guilds
- Pastoralist Livestock Incursions & Human Activity Surveillance
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from core.config import THEME_COLORS, get_active_theme_colors, get_plotly_layout, SPECIES_REGISTRY, canonicalize_species_name
from data.loaders.serengeti_loader import load_serengeti_sample, load_serengeti_summary


def render_wildlife_trends_view(df: pd.DataFrame):
    """Renders the Wildlife Trends & Ecological Dynamics module."""
    palette = get_active_theme_colors()

    st.markdown(
        """
        <div class="wl-hero-banner">
            <span class="wl-badge-pill wl-badge-serengeti">Macro-Ecological Dynamics • Seasons 1–11</span>
            <h1 style="margin: 0.2rem 0 0.4rem 0; font-size: 2.1rem; font-weight: 800;">
                Serengeti Wildlife <span style="color: var(--accent-emerald);">Seasonal Trends & Movement</span>
            </h1>
            <p style="margin: 0; color: var(--text-secondary); font-size: 0.94rem;">
                Tracking seasonal camera-trap detection waves of migratory ungulates, multi-season carnivore occupancy,
                and pastoralist cattle incursions across protected boundaries.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Trend Analysis Scope and Target Selector
    c_f1, c_f2, c_f3 = st.columns([1.5, 1.2, 1.3])
    with c_f1:
        target_species = st.multiselect(
            "Select Fauna for Temporal Tracking",
            options=list(SPECIES_REGISTRY.keys()),
            default=["Blue Wildebeest", "Plains Zebra", "Lion (Panthera leo)", "Cheetah"]
        )
    with c_f2:
        view_mode = st.radio("Temporal Aggregation Mode", ["Monthly Seasonality", "Survey Seasons (S1–S11)"], horizontal=True)
    with c_f3:
        data_scope = st.radio(
            "Data Baseline Scope",
            options=["Active Filter Selection", "Full S1–S11 Baseline"],
            index=0,
            horizontal=True,
            help="Select 'Active Filter Selection' to analyze records matching current sidebar filters, or 'Full S1–S11 Baseline' for all 11 seasons."
        )

    st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)
    
    # Resolve active dataset based on user selection
    if data_scope == "Active Filter Selection":
        sample_df = df.copy() if not df.empty else pd.DataFrame()
        scope_caption = f"Active Selection Filter ({len(sample_df):,} records)"
    else:
        sample_df = load_serengeti_sample()
        scope_caption = f"Full Longitudinal Research Baseline ({len(sample_df):,} records across S1–S11)"

    if not sample_df.empty and "species" in sample_df.columns:
        # Canonicalize species labels (e.g. Lion Female/Male/Cub -> Lion (Panthera leo))
        sample_df["species"] = sample_df["species"].apply(canonicalize_species_name)

    # Multi-Season Detection Trends
    st.markdown(f"### 📈 Seasonal Trajectories & Encounter Rates — <span style='font-size: 0.95rem; color: var(--accent-mint);'>{scope_caption}</span>", unsafe_allow_html=True)
    st.caption("Empirical camera-trap detection frequency reflecting rainfall, forage availability, and seasonal habitat occupancy.")

    has_data = False
    matching_count = 0

    if not sample_df.empty and target_species:
        filtered_df = sample_df[sample_df["species"].isin(target_species)].copy()
        matching_count = len(filtered_df)

        if matching_count > 0:
            has_data = True
            if view_mode == "Monthly Seasonality":
                trend_summary = filtered_df.groupby(["month", "month_name", "species"]).size().reset_index(name="Captures")
                trend_summary = trend_summary.sort_values("month")
                x_col = "month_name"
                x_title = "Calendar Month"
            else:
                # Survey Seasons Mode (S1–S11)
                trend_summary = filtered_df.groupby(["season", "species"]).size().reset_index(name="Captures")
                # Format season cleanly e.g. SER_S11 -> S11
                trend_summary["season_clean"] = trend_summary["season"].apply(
                    lambda s: f"S{s.replace('SER_S', '').replace('S', '')}" if any(c.isdigit() for c in s) else s
                )
                trend_summary["season_num"] = trend_summary["season"].apply(
                    lambda s: int(s.replace("SER_S", "").replace("S", "")) if any(c.isdigit() for c in s) else 99
                )
                trend_summary = trend_summary.sort_values("season_num")
                x_col = "season_clean"
                x_title = "Survey Season (Chronological S1–S11)"

            fig_trend = px.line(
                trend_summary,
                x=x_col,
                y="Captures",
                color="species",
                markers=True,
                color_discrete_sequence=get_plotly_layout()["colorway"]
            )
            layout_trend = get_plotly_layout("Species Detection Trends Across Survey Timeline", height=370)
            layout_trend["xaxis"]["title"]["text"] = x_title
            layout_trend["yaxis"]["title"]["text"] = "Independent Detections"
            fig_trend.update_layout(**layout_trend)
            fig_trend.update_traces(line=dict(width=2.5), marker=dict(size=7))
            st.plotly_chart(fig_trend, width="stretch")

            # Scientific Ecological Caveat
            st.markdown(
                """
                <div class="wl-callout-info" style="font-size: 0.82rem; margin-top: 0.4rem;">
                    <b>Methodological Caveat:</b> Camera-trap encounter frequencies reflect localized sensor triggers.
                    Fluctuations indicate <em>seasonal detection patterns</em> influenced by animal mobility and survey effort,
                    rather than confirmed population shifts, unless verified through aerial transects or GPS telemetry.
                </div>
                """,
                unsafe_allow_html=True
            )

    # Professional Empty State
    if not has_data:
        active_filters_str = ", ".join(target_species) if target_species else "None selected"
        top_species_series = sample_df["species"].value_counts().head(5)
        top_suggestions = ", ".join([f"<b>{sp}</b> ({count:,} sightings)" for sp, count in top_species_series.items()])
        st.markdown(
            f"""
            <div class="wl-card" style="border-left: 4px solid var(--accent-gold); padding: 1.5rem; text-align: center;">
                <h4 style="color: var(--accent-gold); margin: 0 0 0.5rem 0;">No observations available for this species under the selected survey filters.</h4>
                <p style="color: var(--text-secondary); font-size: 0.88rem; margin: 0 0 0.8rem 0; line-height: 1.6;">
                    <b>Active Species Filter:</b> {active_filters_str}<br>
                    <b>Matching Camera Records:</b> {matching_count} records located in current sample.
                </p>
                <div style="font-size: 0.82rem; color: var(--accent-mint);">
                    💡 Tip: Try selecting highly observed savanna species such as {top_suggestions}.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)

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
                color_discrete_sequence=get_plotly_layout()["colorway"][:4]
            )
            layout_diel = get_plotly_layout("24-Hour Diel Activity Profile", height=340)
            layout_diel["xaxis"]["title"]["text"] = "Hour of Day (00:00 - 23:00)"
            layout_diel["yaxis"]["title"]["text"] = "Detections"
            layout_diel["xaxis"]["dtick"] = 3
            layout_diel["margin"] = {"l": 55, "r": 25, "t": 52, "b": 75}
            layout_diel["legend"] = {
                "orientation": "h",
                "yanchor": "top",
                "y": -0.22,
                "xanchor": "center",
                "x": 0.5,
                "title": {"text": ""},
                "font": {"color": palette["text_secondary"], "size": 10.5}
            }
            fig_diel.update_layout(**layout_diel)
            st.plotly_chart(fig_diel, width="stretch")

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
                color_continuous_scale=[palette["scale_low"], palette["alert_crimson"]]
            )
            layout_anth = get_plotly_layout("Human/Cattle Triggers by Site", height=340)
            layout_anth["xaxis"]["title"]["text"] = "Camera Station"
            layout_anth["yaxis"]["title"]["text"] = "Events"
            fig_anth.update_layout(**layout_anth)
            fig_anth.update_coloraxes(showscale=False)
            st.plotly_chart(fig_anth, width="stretch")
        else:
            st.markdown(
                """
                <div class="wl-card" style="border-left: 4px solid var(--accent-sage);">
                    <h4 style="color: var(--accent-sage); margin: 0 0 0.4rem 0;">Perimeter Containment Normal</h4>
                    <p style="color: var(--text-secondary); font-size: 0.86rem; margin: 0;">
                        No unauthorized pastoralist cattle incursions detected in the active filter selection.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
