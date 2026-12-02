"""
WILDLENS - View 3: Species Explorer
Interactive African Savanna Ecological Field Guide & Taxonomy:
- Authentic Wildlife Photography from Wikimedia Commons
- IUCN Red List Assessments & Ecological Trophic Roles
- Measured Empirical Behavior Distributions (Eating, Moving, Resting, Standing)
- Camera-Site Sighting Telemetry from Snapshot Serengeti S1–11
"""
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

from core.config import SPECIES_REGISTRY, THEME_COLORS, get_active_theme_colors, get_plotly_layout, SPECIES_IMG_DIR
from core.metrics import calculate_relative_abundance_index
from data.loaders.serengeti_loader import load_serengeti_sample, load_serengeti_catalog


def render_species_explorer_view(df: pd.DataFrame):
    """Renders the African Wildlife Species Explorer & Taxonomic Field Guide."""
    palette = get_active_theme_colors()

    st.markdown(
        """
        <div class="wl-hero-banner">
            <span class="wl-badge-pill wl-badge-serengeti">Serengeti Field Guide • Taxonomy & Ecology</span>
            <h1 style="margin: 0.2rem 0 0.4rem 0; font-size: 2.1rem; font-weight: 800;">
                Serengeti Wildlife <span style="color: var(--accent-emerald);">Species Explorer</span>
            </h1>
            <p style="margin: 0; color: var(--text-secondary); font-size: 0.94rem;">
                Taxonomic classification, IUCN conservation status, behavioral statistics,
                and empirical camera-trap observation frequencies across the Serengeti ecosystem.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Calculate dataset-wide Relative Abundance Index
    rai_df = calculate_relative_abundance_index(df)
    rai_lookup = dict(zip(rai_df["species"], rai_df["rai"]))
    
    # Species Selection Header
    species_names = list(SPECIES_REGISTRY.keys())
    
    c_sel, c_info = st.columns([1.5, 2.5])
    with c_sel:
        selected_species = st.selectbox(
            "Select African Wildlife Species to Inspect",
            options=species_names,
            index=0
        )
        
    profile = SPECIES_REGISTRY[selected_species]
    iucn_tag = profile["iucn_code"]
    b_class = "badge-iucn-cr" if iucn_tag == "CR" else "badge-iucn-en" if iucn_tag == "EN" else "badge-iucn-vu" if iucn_tag == "VU" else "badge-iucn-nt" if iucn_tag == "NT" else "badge-iucn-lc"
    
    rai_value_display = f"{rai_lookup[selected_species]:.2f}" if selected_species in rai_lookup else "N/A"
    rai_subtext = "events / 100 trap-nights" if selected_species in rai_lookup else "No triggers in active filter"

    # Selected Species Hero Card with Authentic Wildlife Photo
    col_photo, col_details = st.columns([1.0, 1.8])
    
    photo_file = profile.get("photo", "")
    photo_path = SPECIES_IMG_DIR / photo_file
    
    with col_photo:
        if photo_path.exists():
            st.image(str(photo_path), width="stretch", caption=f"Authentic {selected_species} ({profile['scientific_name']})")
        else:
            st.info("Field photograph catalog entry.")
            
    with col_details:
        st.markdown(
            f"""
            <div class="wl-card" style="border-left: 4px solid var(--accent-emerald); height: 100%;">
                <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 8px;">
                    <div>
                        <span class="badge-iucn {b_class}" style="font-size: 0.80rem; padding: 3px 10px;">IUCN: {profile['iucn_status']} ({iucn_tag})</span>
                        <span class="wl-badge-pill wl-badge-emerald" style="margin-left: 6px;">{profile['trophic_level']}</span>
                        <h2 style="margin: 0.3rem 0 0.1rem 0; font-size: 1.8rem; font-weight: 800; color: var(--text-primary);">{selected_species}</h2>
                        <div style="font-size: 1.0rem; font-style: italic; color: var(--accent-sage); margin-bottom: 0.5rem;">{profile['scientific_name']}</div>
                    </div>
                    <div style="text-align: right; background: var(--bg-inset); padding: 0.6rem 1rem; border-radius: 8px; border: 1px solid var(--border-subtle);">
                        <div style="font-size: 0.72rem; text-transform: uppercase; color: var(--text-muted);">Relative Abundance (RAI)</div>
                        <div style="font-size: 1.5rem; font-weight: 800; color: var(--accent-emerald);">{rai_value_display}</div>
                        <div style="font-size: 0.72rem; color: var(--text-secondary);">{rai_subtext}</div>
                    </div>
                </div>
                <p style="color: var(--text-secondary); font-size: 0.90rem; line-height: 1.5; margin: 0.6rem 0;">
                    {profile['description']}
                </p>
                <div style="display: flex; gap: 18px; flex-wrap: wrap; margin-top: 0.8rem; padding-top: 0.6rem; border-top: 1px solid var(--border-subtle); font-size: 0.84rem; color: var(--text-secondary);">
                    <div>🕒 <b>Activity Pattern:</b> <span style="color: var(--text-primary);">{profile['activity_pattern']}</span></div>
                    <div>⚖️ <b>Typical Body Mass:</b> <span style="color: var(--text-primary);">{profile['typical_weight_kg']} kg</span></div>
                    <div>🗺️ <b>Home Range:</b> <span style="color: var(--text-primary);">{profile['home_range_km2']}</span></div>
                    <div>🛡️ <b>Priority:</b> <span style="color: var(--accent-emerald);">{profile['conservation_priority']}</span></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Behavior Breakdown & Spatial Sighting Analytics
    c_chart1, c_chart2 = st.columns(2)
    
    # Load sample for spatial and behavioral analysis (with species alias resolution)
    sample_df = load_serengeti_sample(species=[selected_species])

    with c_chart1:
        st.markdown(f"### 📍 Sightings by Camera-Trap Station ({selected_species})")
        
        if not sample_df.empty:
            site_counts = sample_df["site"].value_counts().head(8).reset_index()
            site_counts.columns = ["Camera Site", "Detections"]
            
            fig_stn = px.bar(
                site_counts,
                x="Detections",
                y="Camera Site",
                orientation="h",
                color="Detections",
                color_continuous_scale=[palette["scale_low"], palette["scale_high"]]
            )
            layout_stn = get_plotly_layout(f"Top Camera Sites for {selected_species} (N={len(sample_df):,})", height=300)
            layout_stn["yaxis"]["autorange"] = "reversed"
            fig_stn.update_layout(**layout_stn)
            fig_stn.update_coloraxes(showscale=False)
            st.plotly_chart(fig_stn, width="stretch")
        else:
            st.markdown(
                f"""
                <div class="wl-card" style="border-left: 4px solid var(--accent-gold); padding: 1.2rem;">
                    <h5 style="color: var(--accent-gold); margin: 0 0 0.3rem 0;">No Station Detections in Current Sample</h5>
                    <p style="color: var(--text-secondary); font-size: 0.84rem; margin: 0;">
                        No camera-trap triggers found for <b>{selected_species}</b> in the active sample split.
                        Select a more abundant species (e.g. Blue Wildebeest, Plains Zebra, Lion, Cheetah) to view spatial encounter hotspots.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

    with c_chart2:
        st.markdown(f"### 🌿 Empirical Behavior Profiles ({selected_species})")
        
        if not sample_df.empty and all(col in sample_df.columns for col in ["standing", "moving", "eating", "resting"]):
            # Compute genuine empirical behavioral consensus from volunteer annotations
            m_stand = round(float(sample_df["standing"].mean()) * 100, 1)
            m_move = round(float(sample_df["moving"].mean()) * 100, 1)
            m_eat = round(float(sample_df["eating"].mean()) * 100, 1)
            m_rest = round(float(sample_df["resting"].mean()) * 100, 1)
            
            behaviors = [
                {"Behavior": "Moving", "Percentage": m_move},
                {"Behavior": "Standing", "Percentage": m_stand},
                {"Behavior": "Eating / Grazing", "Percentage": m_eat},
                {"Behavior": "Resting", "Percentage": m_rest},
            ]
            b_df = pd.DataFrame(behaviors)

            fig_beh = px.bar(
                b_df,
                x="Behavior",
                y="Percentage",
                color="Behavior",
                text=b_df["Percentage"].apply(lambda p: f"{p:.1f}%"),
                color_discrete_sequence=get_plotly_layout()["colorway"][:4]
            )
            layout_beh = get_plotly_layout(f"Measured Behavioral Consensus (N={len(sample_df):,})", height=300)
            layout_beh["yaxis"]["title"]["text"] = "Consensus Score (%)"
            layout_beh["xaxis"]["title"]["text"] = ""
            fig_beh.update_layout(**layout_beh)
            fig_beh.update_traces(textposition="outside")
            st.plotly_chart(fig_beh, width="stretch")
            st.caption(f"Measured citizen-science consensus across {len(sample_df):,} verified observations in Snapshot Serengeti. Note: Behaviors are non-exclusive multi-label annotations and do not sum to 100%.")
            if "species_original" in sample_df.columns and selected_species == "Lion (Panthera leo)":
                demo_counts = sample_df["species_original"].value_counts().to_dict()
                demo_str = " • ".join([f"{k}: {v} ({v/len(sample_df)*100:.1f}%)" for k, v in demo_counts.items()])
                st.caption(f"🦁 **Demographic Sub-Categories (Original Labels):** {demo_str}")
        else:
            st.markdown(
                f"""
                <div class="wl-card" style="border-left: 4px solid var(--accent-sage); padding: 1.2rem;">
                    <h5 style="color: var(--accent-sage); margin: 0 0 0.3rem 0;">No Measured Behavior Records</h5>
                    <p style="color: var(--text-secondary); font-size: 0.84rem; margin: 0;">
                        No behavioral annotation consensus records exist for <b>{selected_species}</b> under current filters.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

    # Monitored Species Reference Roster Cards
    st.markdown("### 📚 Serengeti Monitored Wildlife Roster")
    
    roster_cols = st.columns(4)
    for idx, (sp_name, sp_data) in enumerate(SPECIES_REGISTRY.items()):
        col_idx = idx % 4
        s_tag = sp_data["iucn_code"]
        b_cls = "badge-iucn-cr" if s_tag == "CR" else "badge-iucn-en" if s_tag == "EN" else "badge-iucn-vu" if s_tag == "VU" else "badge-iucn-nt" if s_tag == "NT" else "badge-iucn-lc"
        
        with roster_cols[col_idx]:
            p_file = sp_data.get("photo", "")
            p_path = SPECIES_IMG_DIR / p_file
            
            st.markdown(
                f"""
                <div class="wl-card" style="margin-bottom: 0.8rem; padding: 0.95rem;">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <strong style="color: var(--text-primary); font-size: 0.92rem;">{sp_name}</strong>
                        <span class="badge-iucn {b_cls}">{s_tag}</span>
                    </div>
                    <div style="font-size: 0.78rem; font-style: italic; color: var(--accent-sage); margin-bottom: 0.35rem;">{sp_data['scientific_name']}</div>
                    <div style="font-size: 0.80rem; color: var(--text-secondary); margin-bottom: 0.35rem;">
                        <b>Guild:</b> {sp_data['trophic_level']}
                    </div>
                    <div style="font-size: 0.78rem; color: var(--text-muted);">
                        <b>Diel Rhythm:</b> {sp_data['activity_pattern']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
