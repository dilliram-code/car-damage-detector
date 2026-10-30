"""
Car Damage Detection System - Inference & AI Explainability Engine
Handles model evaluation, Grad-CAM heatmaps, bounding box damage localization,
severity calculation, and repair cost estimation.
"""

import os
import sys
import io
import base64
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.model import CarDamageNet, get_model


class CarDamagePredictor:
    """
    Production-ready AI Inference and Explainability Engine for Car Damage Detection.
    """
    def __init__(self, model_path: str = "models/car_damage_model.pth", img_size: int = 160):
        self.model_path = model_path
        self.img_size = img_size
        self.device = torch.device("cpu")
        self.model = None
        self.classes = CarDamageNet.CLASSES
        self.is_loaded = False

        self.transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.load_model()

    def load_model(self) -> bool:
        if os.path.exists(self.model_path):
            try:
                checkpoint = torch.load(self.model_path, map_location=self.device)
                self.classes = checkpoint.get("classes", CarDamageNet.CLASSES)
                self.img_size = checkpoint.get("img_size", self.img_size)

                self.model = get_model(num_classes=len(self.classes)).to(self.device)
                self.model.load_state_dict(checkpoint["model_state_dict"])
                self.model.eval()
                self.is_loaded = True
                print(f"[Predictor] Model successfully loaded from {self.model_path}")
                return True
            except Exception as e:
                print(f"[Predictor] Error loading model from {self.model_path}: {e}")
                self.is_loaded = False
                return False
        else:
            print(f"[Predictor] Model file {self.model_path} not found yet (training in progress or pending).")
            # Fallback to randomly initialized model for testing pipeline before training completes
            self.model = get_model(num_classes=len(self.classes)).to(self.device)
            self.model.eval()
            self.is_loaded = False
            return False

    def reload_if_needed(self):
        """Reloads checkpoint if it has recently finished training."""
        if not self.is_loaded and os.path.exists(self.model_path):
            self.load_model()

    def preprocess_image(self, image_input: Union[str, bytes, Image.Image]) -> Tuple[Image.Image, torch.Tensor]:
        """Loads and transforms image into PIL and PyTorch tensor."""
        if isinstance(image_input, str):
            pil_img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, bytes):
            pil_img = Image.open(io.BytesIO(image_input)).convert("RGB")
        elif isinstance(image_input, Image.Image):
            pil_img = image_input.convert("RGB")
        else:
            raise ValueError("Unsupported image input type")

        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        return pil_img, tensor

    def compute_gradcam(self, input_tensor: torch.Tensor, target_class_idx: int) -> np.ndarray:
        """
        Computes Grad-CAM activation map for the given input tensor and target class.
        Returns a 2D numpy array in range [0, 1] at the original input tensor size.
        """
        self.model.eval()
        input_tensor.requires_grad_(True)

        features = self.model.extract_features(input_tensor)
        features.retain_grad()

        pooled = self.model.gap(features)
        flat = torch.flatten(pooled, 1)
        logits = self.model.classifier(flat)

        score = logits[0, target_class_idx]
        score.backward()

        grads = features.grad
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * features).sum(dim=1, keepdim=True))

        cam = F.interpolate(cam, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam

    def extract_damage_bounding_boxes(
        self,
        cam_map: np.ndarray,
        orig_w: int,
        orig_h: int,
        class_name: str,
        threshold: float = 0.40
    ) -> Tuple[List[Dict], np.ndarray]:
        """
        Extracts bounding boxes of damage regions from the Grad-CAM activation map.
        Scales coordinates to the original image dimensions.
        """
        is_normal = "Normal" in class_name
        if is_normal:
            return [], np.zeros((orig_h, orig_w), dtype=np.uint8)

        # Resize CAM to original image dimensions
        cam_orig = cv2.resize(cam_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        cam_uint8 = np.uint8(255 * cam_orig)

        # Threshold and morphological cleanup
        _, binary = cv2.threshold(cam_uint8, int(255 * threshold), 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        total_image_area = orig_w * orig_h

        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            box_area = w * h
            area_pct = (box_area / total_image_area) * 100.0

            # Filter out tiny noise (less than 1.2% of image)
            if area_pct < 1.2:
                continue

            # Compute regional activation intensity
            roi = cam_orig[y:y+h, x:x+w]
            mean_intensity = float(roi.mean()) if roi.size > 0 else 0.5
            box_severity = min(100, int(mean_intensity * 100))

            box_type = "Crushed Structure" if "Crushed" in class_name else "Impact / Breakage"

            boxes.append({
                "x": int(x),
                "y": int(y),
                "width": int(w),
                "height": int(h),
                "area_percent": round(area_pct, 1),
                "intensity": round(mean_intensity, 2),
                "damage_type": box_type,
                "severity_score": box_severity
            })

        # Sort by area descending
        boxes.sort(key=lambda b: b["area_percent"], reverse=True)
        return boxes, cam_orig

    def generate_visualizations(
        self,
        pil_img: Image.Image,
        cam_orig: np.ndarray,
        boxes: List[Dict],
        class_name: str
    ) -> Tuple[str, str]:
        """
        Generates base64 encoded images:
          1. Heatmap overlay image
          2. Annotated bounding box image
        """
        orig_np = np.array(pil_img)
        orig_bgr = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)
        h, w = orig_bgr.shape[:2]

        is_normal = "Normal" in class_name

        # --- 1. Heatmap Overlay ---
        if is_normal or cam_orig.max() < 1e-4:
            heatmap_bgr = orig_bgr.copy()
            # Draw subtle green watermark
            cv2.putText(
                heatmap_bgr, "No Structural Damage Detected (Normal)",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 100), 2, cv2.LINE_AA
            )
        else:
            heatmap_color = cv2.applyColorMap(np.uint8(255 * cam_orig), cv2.COLORMAP_JET)
            heatmap_bgr = cv2.addWeighted(orig_bgr, 0.55, heatmap_color, 0.45, 0)

        # --- 2. Bounding Box Annotated Image ---
        annotated_bgr = orig_bgr.copy()
        if is_normal:
            cv2.rectangle(annotated_bgr, (15, 15), (w - 15, h - 15), (0, 220, 80), 2)
            cv2.putText(
                annotated_bgr, "STATUS: UNDAMAGED",
                (30, 50), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 220, 80), 2, cv2.LINE_AA
            )
        else:
            is_crushed = "Crushed" in class_name
            box_color = (40, 60, 255) if is_crushed else (0, 165, 255)  # Red for crushed, Amber for breakage

            for idx, box in enumerate(boxes):
                x, y, bw, bh = box["x"], box["y"], box["width"], box["height"]

                # Draw glowing rounded corners
                cv2.rectangle(annotated_bgr, (x, y), (x + bw, y + bh), box_color, 3)

                # Label tag
                tag_text = f"#{idx+1} {box['damage_type']} ({box['severity_score']}%)"
                (tw, th), _ = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)

                tag_y = max(y - 8, th + 10)
                cv2.rectangle(
                    annotated_bgr,
                    (x, tag_y - th - 6),
                    (x + tw + 12, tag_y + 4),
                    box_color,
                    -1
                )
                cv2.putText(
                    annotated_bgr,
                    tag_text,
                    (x + 6, tag_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

        # Encode to base64
        _, heat_buf = cv2.imencode(".png", heatmap_bgr)
        heatmap_base64 = base64.b64encode(heat_buf).decode("utf-8")

        _, annot_buf = cv2.imencode(".png", annotated_bgr)
        annotated_base64 = base64.b64encode(annot_buf).decode("utf-8")

        return f"data:image/png;base64,{heatmap_base64}", f"data:image/png;base64,{annotated_base64}"

    def calculate_severity(self, class_name: str, confidence: float, boxes: List[Dict]) -> Tuple[int, str]:
        """
        Calculates damage severity percentage (0 - 100%) and categorizes severity level.
        """
        if "Normal" in class_name:
            severity = int(max(0, 5 - (confidence * 5)))
            level = "Undamaged"
        elif "Breakage" in class_name:
            total_area = sum(b["area_percent"] for b in boxes)
            area_factor = min(30, total_area * 0.8)
            base_severity = 30 + (confidence * 20) + area_factor
            severity = int(min(65, max(25, base_severity)))
            level = "Minor" if severity < 45 else "Moderate"
        else:  # Crushed
            total_area = sum(b["area_percent"] for b in boxes)
            area_factor = min(35, total_area * 1.0)
            base_severity = 60 + (confidence * 20) + area_factor
            severity = int(min(98, max(65, base_severity)))
            level = "Severe"

        return severity, level

    def estimate_repair_cost(
        self,
        class_name: str,
        severity_score: int,
        labor_rate_per_hour: float = 95.0,
        currency_symbol: str = "$"
    ) -> Dict:
        """
        Intelligent automotive repair cost and insurance recommendation engine.
        """
        location = "Front" if class_name.startswith("F_") else "Rear"
        damage_type = "Normal" if "Normal" in class_name else ("Crushed" if "Crushed" in class_name else "Breakage")

        if damage_type == "Normal":
            items = [
                {"name": "Multi-point Visual Inspection", "category": "Diagnostics", "cost": 65.0},
                {"name": "Sensors & Diagnostics Scan", "category": "Diagnostics", "cost": 45.0}
            ]
            labor_hours = 0.5
            labor_cost = labor_hours * labor_rate_per_hour
            parts_cost = sum(i["cost"] for i in items)
            total = parts_cost + labor_cost
            min_cost = 0.0
            max_cost = round(total, 2)
            expected_cost = round(total, 2)
            repair_time = "Same day inspection (1-2 hours)"
            driveable = "Safe to drive"
            insurance_recommendation = "No insurance claim required. Vehicle exterior shows no detectable damage."

        elif damage_type == "Breakage" and location == "Front":
            items = [
                {"name": "Front Bumper Cover Repair / Reconditioning", "category": "Body Parts", "cost": 380.0},
                {"name": "Headlamp Assembly (Lens / Housing)", "category": "Lighting", "cost": 550.0},
                {"name": "Front Radiator Grille & Trim Panel", "category": "Trim", "cost": 220.0},
                {"name": "ADAS Front Radar / Parking Sensor Recalibration", "category": "Electronics", "cost": 200.0},
                {"name": "Primer, Basecoat & Clearcoat Refinish", "category": "Paint", "cost": 360.0}
            ]
            labor_hours = 5.5
            labor_cost = labor_hours * labor_rate_per_hour
            parts_cost = sum(i["cost"] for i in items)
            expected_cost = round(parts_cost + labor_cost, 2)
            min_cost = round(expected_cost * 0.82, 2)
            max_cost = round(expected_cost * 1.25, 2)
            repair_time = "2 - 3 business days"
            driveable = "Conditionally driveable (if headlamp works at night)"
            insurance_recommendation = "Direct Repair Program (DRP) recommended. Typical comprehensive / collision claim deductible applies."

        elif damage_type == "Crushed" and location == "Front":
            items = [
                {"name": "Front Hood Panel Replacement (OEM)", "category": "Body Parts", "cost": 850.0},
                {"name": "Front Bumper Assembly & Reinforcement Bar", "category": "Structural", "cost": 950.0},
                {"name": "Dual Headlamp Assemblies (LED/Matrix)", "category": "Lighting", "cost": 1100.0},
                {"name": "Radiator Support Core & Condenser Assembly", "category": "Mechanical", "cost": 720.0},
                {"name": "Frame / Unibody Bench Pull & Realignment", "category": "Structural", "cost": 650.0},
                {"name": "Full Front-End Color Match, Blend & Clearcoat", "category": "Paint", "cost": 880.0},
                {"name": "Coolant Flush & Front Sensor Calibration", "category": "Electronics", "cost": 280.0}
            ]
            labor_hours = 18.0
            labor_cost = labor_hours * labor_rate_per_hour
            parts_cost = sum(i["cost"] for i in items)
            expected_cost = round(parts_cost + labor_cost, 2)
            min_cost = round(expected_cost * 0.85, 2)
            max_cost = round(expected_cost * 1.30, 2)
            repair_time = "7 - 12 business days"
            driveable = "DO NOT DRIVE - Towing to certified body shop required"
            insurance_recommendation = "Major collision claim. Certified collision center appraisal recommended. If vehicle book value < $12,000, assess total loss threshold."

        elif damage_type == "Breakage" and location == "Rear":
            items = [
                {"name": "Rear Bumper Cover Repair & Reconditioning", "category": "Body Parts", "cost": 340.0},
                {"name": "Tail Light Lens & Assembly Replacement", "category": "Lighting", "cost": 420.0},
                {"name": "Rear Ultrasonic Parking Sensors (x2)", "category": "Electronics", "cost": 160.0},
                {"name": "Rear Bumper Texture & Clearcoat Refinish", "category": "Paint", "cost": 310.0}
            ]
            labor_hours = 4.0
            labor_cost = labor_hours * labor_rate_per_hour
            parts_cost = sum(i["cost"] for i in items)
            expected_cost = round(parts_cost + labor_cost, 2)
            min_cost = round(expected_cost * 0.80, 2)
            max_cost = round(expected_cost * 1.20, 2)
            repair_time = "1 - 2 business days"
            driveable = "Driveable with caution (ensure red tail light is visible)"
            insurance_recommendation = "Standard minor claim. Often falls close to standard $500 deductible; compare out-of-pocket vs insurance claim."

        else:  # Crushed and location == "Rear"
            items = [
                {"name": "Rear Trunk / Liftgate Shell Replacement", "category": "Body Parts", "cost": 920.0},
                {"name": "Rear Quarter Panel Structural Repair", "category": "Structural", "cost": 1150.0},
                {"name": "Rear Bumper Cover & Impact Absorber", "category": "Body Parts", "cost": 680.0},
                {"name": "Tail Lamp Assemblies (x2)", "category": "Lighting", "cost": 750.0},
                {"name": "Trunk Floor Pan Inspection & Alignment", "category": "Structural", "cost": 520.0},
                {"name": "Rear Backup Camera & Cross-Traffic Radar Calibration", "category": "Electronics", "cost": 240.0},
                {"name": "Two-Stage Quarter Panel Blend & Clearcoat", "category": "Paint", "cost": 790.0}
            ]
            labor_hours = 15.0
            labor_cost = labor_hours * labor_rate_per_hour
            parts_cost = sum(i["cost"] for i in items)
            expected_cost = round(parts_cost + labor_cost, 2)
            min_cost = round(expected_cost * 0.85, 2)
            max_cost = round(expected_cost * 1.28, 2)
            repair_time = "6 - 10 business days"
            driveable = "DO NOT DRIVE - Rear trunk latch or exhaust integrity compromised"
            insurance_recommendation = "Collision claim strongly advised. Request rental car coverage during repair."

        return {
            "currency": currency_symbol,
            "parts_cost": round(parts_cost, 2),
            "labor_hours": round(labor_hours, 1),
            "labor_rate_per_hour": labor_rate_per_hour,
            "labor_cost": round(labor_cost, 2),
            "min_cost": min_cost,
            "max_cost": max_cost,
            "expected_cost": expected_cost,
            "repair_time": repair_time,
            "driveability": driveable,
            "insurance_recommendation": insurance_recommendation,
            "itemized_parts": items
        }

    def predict(
        self,
        image_input: Union[str, bytes, Image.Image],
        labor_rate: float = 95.0
    ) -> Dict:
        """
        Complete end-to-end car damage analysis pipeline.
        """
        self.reload_if_needed()

        pil_img, tensor = self.preprocess_image(image_input)
        orig_w, orig_h = pil_img.size

        # Model forward
        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_class = self.classes[pred_idx]
        confidence = float(probs[pred_idx])

        # All class probabilities
        class_probabilities = []
        for idx, cname in enumerate(self.classes):
            class_probabilities.append({
                "class_name": cname,
                "label": CarDamageNet.CLASS_LABELS.get(cname, cname),
                "probability": round(float(probs[idx]) * 100.0, 2)
            })
        class_probabilities.sort(key=lambda p: p["probability"], reverse=True)

        # Grad-CAM heatmap
        cam_map = self.compute_gradcam(tensor, pred_idx)

        # Extract damage bounding boxes
        boxes, cam_orig = self.extract_damage_bounding_boxes(
            cam_map, orig_w, orig_h, pred_class, threshold=0.38
        )

        # Visualizations
        heatmap_url, annotated_url = self.generate_visualizations(
            pil_img, cam_orig, boxes, pred_class
        )

        # Original image base64
        orig_buffer = io.BytesIO()
        pil_img.save(orig_buffer, format="JPEG", quality=85)
        orig_base64 = base64.b64encode(orig_buffer.getvalue()).decode("utf-8")
        original_image_url = f"data:image/jpeg;base64,{orig_base64}"

        # Severity
        severity_score, severity_level = self.calculate_severity(pred_class, confidence, boxes)

        # Cost estimation
        cost_estimate = self.estimate_repair_cost(
            pred_class, severity_score, labor_rate_per_hour=labor_rate
        )

        location = "Front" if pred_class.startswith("F_") else "Rear"
        damage_type = "Normal" if "Normal" in pred_class else ("Crushed" if "Crushed" in pred_class else "Breakage")

        return {
            "prediction": {
                "class_name": pred_class,
                "label": CarDamageNet.CLASS_LABELS.get(pred_class, pred_class),
                "confidence_percent": round(confidence * 100.0, 2),
                "location": location,
                "damage_type": damage_type,
                "severity_score": severity_score,
                "severity_level": severity_level
            },
            "probabilities": class_probabilities,
            "damage_bounding_boxes": boxes,
            "damage_regions_count": len(boxes),
            "repair_estimate": cost_estimate,
            "images": {
                "original": original_image_url,
                "heatmap": heatmap_url,
                "annotated": annotated_url
            },
            "image_meta": {
                "width": orig_w,
                "height": orig_h,
                "aspect_ratio": round(orig_w / orig_h, 2)
            }
        }


# Global singleton instance
_predictor_instance: Optional[CarDamagePredictor] = None


def get_predictor() -> CarDamagePredictor:
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = CarDamagePredictor()
    return _predictor_instance

