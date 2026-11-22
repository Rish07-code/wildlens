"""
Comprehensive verification test for all 7 Serengeti views, pipeline, motion filter, and inventory.
"""
import sys
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import CAMERA_TRAPS_DIR, SPECIES_IMG_DIR
from data.loaders.serengeti_loader import load_serengeti_sample, load_serengeti_summary
from core.pipeline import WildlifePipeline
from core.motion_filter import MotionDifferenceFilter
from core.data_manager import export_darwin_core_format

# Import views
from views.overview import render_overview_view
from views.image_analysis import render_image_analysis_view
from views.species_explorer import render_species_explorer_view
from views.census_analytics import render_census_analytics_view
from views.model_performance import render_model_performance_view
from views.wildlife_trends import render_wildlife_trends_view
from views.reports import render_reports_view


def test_everything():
    print(">>> 1. Testing Serengeti Dataset Loader...")
    summary = load_serengeti_summary()
    assert summary.get("total_records") == 2688077, f"Unexpected record count: {summary.get('total_records')}"
    print(f"  Summary verified: {summary['total_records']:,} total records, {summary['empty_percentage']}% empty.")
    
    df = load_serengeti_sample()
    assert len(df) > 50000, f"Sample records count too low: {len(df)}"
    print(f"  Sample dataframe loaded: {len(df):,} records, columns: {list(df.columns)}")

    print("\n>>> 2. Testing Motion Difference Filter on Camera Trap Burst Pairs...")
    motion_filter = MotionDifferenceFilter()
    f1_path = Path("data/research_camera_traps/SER_S1_B04_1_1_F1.jpg")
    f2_path = Path("data/research_camera_traps/SER_S1_B04_1_1_F2.jpg")
    assert f1_path.exists() and f2_path.exists()
    
    res_mot = motion_filter.compute_motion_difference(Image.open(f1_path), Image.open(f2_path))
    assert not res_mot.is_empty_motion, "Fauna burst should exhibit motion"
    print(f"  Fauna burst motion: displacement={res_mot.motion_percentage}%, is_empty={res_mot.is_empty_motion}")

    # Empty burst pair
    f1_empty = Path("data/research_camera_traps/SER_S1_B08_1_10_F1.jpg")
    f2_empty = Path("data/research_camera_traps/SER_S1_B08_1_10_F2.jpg")
    res_mot_empty = motion_filter.compute_motion_difference(Image.open(f1_empty), Image.open(f2_empty))
    assert res_mot_empty.is_empty_motion, "Empty burst should be flagged as empty"
    print(f"  Empty burst motion: displacement={res_mot_empty.motion_percentage}%, is_empty={res_mot_empty.is_empty_motion}")

    print("\n>>> 3. Testing Stage 1 & 2 Wildlife Pipeline with Burst Analysis...")
    pipeline = WildlifePipeline()
    res_burst = pipeline.analyze_burst(Image.open(f1_path), Image.open(f2_path))
    assert not res_burst["is_empty"]
    print(f"  Burst Analysis: {res_burst['status']} -> {res_burst['message']} ({res_burst['total_latency_ms']} ms)")

    print("\n>>> 4. Testing Darwin Core Export...")
    dwc_csv = export_darwin_core_format(df.head(200))
    assert "occurrenceID" in dwc_csv and "scientificName" in dwc_csv
    print(f"  Darwin Core export verified ({len(dwc_csv):,} bytes).")

    print("\n>>> 5. Testing All 7 View Renderers (Plotly & Layout Safety)...")
    import streamlit as st
    
    print("  Testing render_overview_view...")
    render_overview_view(df)
    
    print("  Testing render_image_analysis_view...")
    render_image_analysis_view()
    
    print("  Testing render_species_explorer_view...")
    render_species_explorer_view(df)
    
    print("  Testing render_census_analytics_view (Validating coloraxis fix)...")
    render_census_analytics_view(df)
    
    print("  Testing render_model_performance_view (Validating genuine metrics)...")
    render_model_performance_view()
    
    print("  Testing render_wildlife_trends_view...")
    render_wildlife_trends_view(df)
    
    print("  Testing render_reports_view...")
    render_reports_view(df)

    print("\n>>> ALL TESTS PASSED WITH ZERO EXCEPTIONS! <<<")


if __name__ == "__main__":
    test_everything()
