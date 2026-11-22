"""
WILDLENS - End-to-End Wildlife Intelligence Pipeline
Coordinates Stage 1 (Screening, Motion Difference & Empty Frame Filter) and Stage 2 (Species Classification).
"""
from typing import Dict, Any, Optional
from PIL import Image

from core.detector import ModularWildlifeDetector, annotate_image_detections, DetectionResult
from core.classifier import ModularSpeciesClassifier, SpeciesPrediction
from core.motion_filter import MotionDifferenceFilter, MotionFilterResult


class WildlifePipeline:
    """
    Dual-Stage Conservation Intelligence Pipeline:
    Stage 1: Camera Trap Screening & Empty-Frame Rejection (Temporal Burst Differencing & MegaDetector).
    Stage 2: Fine-Grained Wildlife Species Classification (PyTorch WildLensCNN Residual Backbone).
    """
    
    def __init__(self, detector_weights: Optional[str] = None, classifier_weights: Optional[str] = None):
        self.detector = ModularWildlifeDetector(detector_weights)
        self.classifier = ModularSpeciesClassifier(classifier_weights)
        self.motion_filter = MotionDifferenceFilter()

    def analyze_burst(
        self, 
        frame1: Image.Image, 
        frame2: Image.Image, 
        reject_empty: bool = True
    ) -> Dict[str, Any]:
        """
        Executes sequential two-stage camera trap burst analysis using temporal motion differencing.
        """
        motion_res: MotionFilterResult = self.motion_filter.compute_motion_difference(frame1, frame2)

        # Stage 1: Check motion difference screening
        if motion_res.is_empty_motion and reject_empty:
            return {
                "is_empty": True,
                "status": "REJECTED_EMPTY_FRAME",
                "screening_stage": "Stage-1 Temporal Motion Screening",
                "message": f"Empty frame screened out ({motion_res.motion_percentage}% motion area, delta={motion_res.mean_pixel_diff}). Saved classification compute.",
                "motion_result": motion_res,
                "detector_result": None,
                "classifier_result": None,
                "annotated_image": motion_res.motion_heatmap,
                "total_latency_ms": motion_res.inference_time_ms
            }

        # Stage 2: Animal detected by motion or screening bypassed
        det_result: DetectionResult = self.detector.detect(frame2)
        crop_box = det_result.boxes[0].bbox if det_result.boxes else None
        cls_result: SpeciesPrediction = self.classifier.classify(frame2, crop_box)

        # Annotate image with species label
        annotated_img = annotate_image_detections(
            frame2, 
            det_result, 
            species_label=cls_result.top_species
        )

        total_latency = motion_res.inference_time_ms + det_result.inference_time_ms + cls_result.inference_time_ms

        return {
            "is_empty": False,
            "status": "ANIMAL_DETECTED",
            "screening_stage": "Stage-1 Motion Screening + Stage-2 Species Classification",
            "message": f"Identified: {cls_result.top_species} ({cls_result.scientific_name})",
            "motion_result": motion_res,
            "detector_result": det_result,
            "classifier_result": cls_result,
            "annotated_image": annotated_img,
            "total_latency_ms": round(total_latency, 2)
        }

    def analyze_frame(self, image: Image.Image, reject_empty: bool = True) -> Dict[str, Any]:
        """
        Executes sequential two-stage camera trap analysis for single frames.
        """
        # Run single-frame spatial motion / edge filter
        motion_res: MotionFilterResult = self.motion_filter.compute_motion_difference(image, None)
        
        # Stage 1: Detection & Empty Screening
        det_result: DetectionResult = self.detector.detect(image)
        
        # If frame is empty and reject_empty is active:
        is_empty = det_result.is_empty or motion_res.is_empty_motion
        if is_empty and reject_empty:
            annotated_img = annotate_image_detections(image, det_result)
            return {
                "is_empty": True,
                "status": "REJECTED_EMPTY_FRAME",
                "screening_stage": "Stage-1 Spatial Screening",
                "message": "Empty frame rejected (No significant animal signatures detected). Saved classification compute.",
                "motion_result": motion_res,
                "detector_result": det_result,
                "classifier_result": None,
                "annotated_image": annotated_img,
                "total_latency_ms": det_result.inference_time_ms + motion_res.inference_time_ms
            }

        # Stage 2: Species Classification
        crop_box = det_result.boxes[0].bbox if det_result.boxes else None
        cls_result: SpeciesPrediction = self.classifier.classify(image, crop_box)
        
        # Annotate image with species label
        annotated_img = annotate_image_detections(
            image, 
            det_result, 
            species_label=cls_result.top_species
        )
        
        total_latency = det_result.inference_time_ms + motion_res.inference_time_ms + cls_result.inference_time_ms
        
        return {
            "is_empty": False,
            "status": "ANIMAL_DETECTED",
            "screening_stage": "Stage-1 Feature Screening + Stage-2 Species Classification",
            "message": f"Detected: {cls_result.top_species} ({cls_result.scientific_name})",
            "motion_result": motion_res,
            "detector_result": det_result,
            "classifier_result": cls_result,
            "annotated_image": annotated_img,
            "total_latency_ms": round(total_latency, 2)
        }
