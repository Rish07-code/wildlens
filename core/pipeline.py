"""
WILDLENS - End-to-End Wildlife Intelligence Pipeline
Coordinates Stage 1 (Screening, Motion Difference & Empty Frame Filter) and Stage 2 (Species Classification).
"""
from typing import Dict, Any, Optional, List, Tuple
from PIL import Image

from core.detector import ModularWildlifeDetector, annotate_image_detections, DetectionResult, DetectionBox
from core.classifier import ModularSpeciesClassifier, SpeciesPrediction
from core.motion_filter import MotionDifferenceFilter, MotionFilterResult


def filter_and_select_candidate_box(boxes: List[Tuple[float, float, float, float]]) -> Optional[Tuple[float, float, float, float]]:
    """
    Validates normalized candidate bounding boxes from motion differencing.
    Rejects degenerate slivers (<0.03 size), out-of-frame coordinates, and entire-frame boundaries (>0.85 area).
    Selects the dominant candidate region sorted by area descending.
    """
    valid_boxes = []
    for b in boxes:
        xmin, ymin, xmax, ymax = b
        xmin = max(0.0, min(1.0, float(xmin)))
        ymin = max(0.0, min(1.0, float(ymin)))
        xmax = max(0.0, min(1.0, float(xmax)))
        ymax = max(0.0, min(1.0, float(ymax)))

        bw = xmax - xmin
        bh = ymax - ymin
        area = bw * bh

        if bw > 0.03 and bh > 0.03 and 0.003 < area < 0.85 and bh < 0.92:
            valid_boxes.append((xmin, ymin, xmax, ymax, area))

    if not valid_boxes:
        return None

    valid_boxes.sort(key=lambda x: x[4], reverse=True)
    best = valid_boxes[0]
    return (best[0], best[1], best[2], best[3])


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

        # Stage 2: Pass candidate motion box to detector result and classifier
        candidate_box = None
        if motion_res.bounding_boxes:
            candidate_box = filter_and_select_candidate_box(motion_res.bounding_boxes)

        if candidate_box is not None:
            det_box = DetectionBox(
                category="motion_candidate",
                confidence=None, # Do not fabricate detector confidence from motion score
                bbox=candidate_box,
                is_empty=False,
                source="motion_differencing"
            )
            det_result = DetectionResult(
                is_empty=False,
                top_category="motion_candidate",
                confidence=None,
                boxes=[det_box],
                inference_time_ms=motion_res.inference_time_ms,
                model_backend="Stage-1 Temporal Motion Differencing (OpenCV)"
            )
            crop_box = list(candidate_box)
        else:
            # Fallback to detector
            det_result = self.detector.detect(frame2)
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
            "screening_stage": "Stage-1 Motion Differencing + Stage-2 Species Classification",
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
