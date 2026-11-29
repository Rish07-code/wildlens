"""
LEGACY TEST — Pre-Serengeti Prototype (2026-11 Archive)
========================================================
This test references the pre-Serengeti WILDLENS architecture which used
generate_baseline_camera_trap_records() from core.data_manager and
sample images from SAMPLE_IMG_DIR. Both have been superseded by the
Snapshot Serengeti integration.

THIS TEST IS NOT PART OF THE ACTIVE TEST SUITE.

Active tests:
  python scratch/test_serengeti_all_views.py
  python scratch/test_rai_calculation.py
  python scratch/test_rai_unit.py

Archived: 2026-11 during Correction 7 — preserved for reference, not deleted.
"""
import sys
print("[LEGACY TEST] This file is an archived pre-Serengeti integration test.")
print("[LEGACY TEST] It is NOT compatible with the current Snapshot Serengeti architecture.")
print("[LEGACY TEST] Run: python scratch/test_serengeti_all_views.py  for the active test suite.")
sys.exit(0)

# ---- LEGACY CODE BELOW — NOT EXECUTED ----
# Original imports preserved for historical reference:
from pathlib import Path
from PIL import Image

# Add workspace to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.data_manager import generate_baseline_camera_trap_records, export_darwin_core_format
from core.metrics import (
    calculate_trap_nights, 
    calculate_relative_abundance_index, 
    calculate_diel_activity, 
    calculate_empty_frame_efficiency, 
    compute_model_benchmark_metrics
)
from core.pipeline import WildlifePipeline
from core.config import SAMPLE_IMG_DIR

def run_tests():
    print("[1/5] Testing Baseline Data Generation...")
    df = generate_baseline_camera_trap_records()
    assert len(df) > 500, f"Expected >500 records, got {len(df)}"
    print(f"  -> Generated {len(df)} records across {df['station_id'].nunique()} stations.")
    
    print("[2/5] Testing Ecological Metrics Engine...")
    tn = calculate_trap_nights(df)
    assert tn > 0, "Trap nights must be > 0"
    print(f"  -> Total Trap-Nights: {tn}")
    
    rai_df = calculate_relative_abundance_index(df)
    assert not rai_df.empty, "RAI dataframe must not be empty"
    print(f"  -> Computed RAI for {len(rai_df)} species. Top: {rai_df.iloc[0]['species']} (RAI: {rai_df.iloc[0]['rai']})")
    
    hours, density = calculate_diel_activity(df, "Bengal Tiger")
    assert len(hours) == 24 and len(density) == 24, "Diel activity must cover 24 hours"
    print(f"  -> Diel activity computed. Sum density: {density.sum():.2f}")
    
    eff = calculate_empty_frame_efficiency(df)
    assert eff["empty_pct"] > 40, "Empty percentage should reflect realistic field conditions (~58%)"
    print(f"  -> Empty frame rejection efficiency: {eff['empty_pct']}% ({eff['hours_saved_est']} hrs saved)")
    
    print("[3/5] Testing Darwin Core Export...")
    dwc_csv = export_darwin_core_format(df)
    assert "occurrenceID" in dwc_csv and "scientificName" in dwc_csv, "Darwin Core format invalid"
    print(f"  -> Darwin Core export verified ({len(dwc_csv)} bytes).")

    print("[4/5] Testing Stage 1 & 2 Wildlife Pipeline...")
    pipeline = WildlifePipeline()
    
    # Test on Tiger image
    tiger_path = SAMPLE_IMG_DIR / "tiger_trail_ir.jpg"
    assert tiger_path.exists(), f"Sample image {tiger_path} not found"
    img_tiger = Image.open(tiger_path)
    res_tiger = pipeline.analyze_frame(img_tiger, reject_empty=True)
    assert res_tiger["status"] == "ANIMAL_DETECTED", f"Expected animal detected, got {res_tiger['status']}"
    assert res_tiger["classifier_result"] is not None
    print(f"  -> Animal frame analysis passed: {res_tiger['message']} ({res_tiger['total_latency_ms']} ms)")
    
    # Test on Empty frame image
    empty_path = SAMPLE_IMG_DIR / "empty_wind_branches.jpg"
    assert empty_path.exists(), f"Sample image {empty_path} not found"
    img_empty = Image.open(empty_path)
    res_empty = pipeline.analyze_frame(img_empty, reject_empty=True)
    print(f"  -> Empty frame analysis result: status={res_empty['status']} (is_empty={res_empty['is_empty']})")
    
    print("[5/5] Testing Model Benchmark Telemetry...")
    bench = compute_model_benchmark_metrics()
    assert bench["detector_metrics"]["mAP_50"] > 0.8
    print(f"  -> Verified benchmark metrics: mAP@50={bench['detector_metrics']['mAP_50']}")

    print("\n>>> ALL TESTS PASSED SUCCESSFULLY! <<<")

if __name__ == "__main__":
    run_tests()
