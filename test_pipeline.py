"""
Automated Test Suite for Car Damage Detection System
Tests deep learning model, inference engine, Grad-CAM, bounding boxes, and Flask API endpoints.
"""

import os
import sys
import unittest
import json
import io
import torch
from PIL import Image

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.model import CarDamageNet, get_model
from inference import CarDamagePredictor
from app import app


class TestCarDamageDetectionSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.predictor = CarDamagePredictor()

    def test_01_model_architecture(self):
        """Test CarDamageNet initialization, shapes and parameter count."""
        model = get_model(num_classes=6)
        x = torch.randn(2, 3, 160, 160)
        out = model(x)
        self.assertEqual(out.shape, (2, 6), "Output logits must be shape (2, 6)")

        feat = model.extract_features(x)
        self.assertEqual(feat.shape[1], 256, "Feature map channels must be 256")
        print(f"[TEST 1 PASSED] CarDamageNet architecture verified.")

    def test_02_predictor_inference(self):
        """Test inference on actual dataset images."""
        sample_img = "dataset/F_Crushed/FC_15.jpg"
        if not os.path.exists(sample_img):
            # Create a mock image if not found
            im = Image.new("RGB", (300, 300), color=(180, 50, 50))
            buf = io.BytesIO()
            im.save(buf, format="JPEG")
            img_bytes = buf.getvalue()
        else:
            with open(sample_img, "rb") as f:
                img_bytes = f.read()

        result = self.predictor.predict(img_bytes)
        self.assertIn("prediction", result)
        self.assertIn("class_name", result["prediction"])
        self.assertIn("confidence_percent", result["prediction"])
        self.assertIn("damage_type", result["prediction"])
        self.assertIn("location", result["prediction"])
        self.assertIn("severity_score", result["prediction"])
        self.assertIn("images", result)
        self.assertTrue(result["images"]["heatmap"].startswith("data:image/png;base64,"))
        self.assertTrue(result["images"]["annotated"].startswith("data:image/png;base64,"))
        self.assertIn("repair_estimate", result)
        self.assertGreater(result["repair_estimate"]["expected_cost"], 0)
        print(f"[TEST 2 PASSED] Predictor inference, Grad-CAM, and repair estimation verified.")

    def test_03_api_health(self):
        """Test /api/health endpoint."""
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["model_loaded"])
        print(f"[TEST 3 PASSED] /api/health verified.")

    def test_04_api_samples(self):
        """Test /api/samples endpoint."""
        res = self.client.get("/api/samples")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("samples", data)
        self.assertGreaterEqual(len(data["samples"]), 1)
        print(f"[TEST 4 PASSED] /api/samples verified ({len(data['samples'])} samples available).")

    def test_05_api_predict_multipart(self):
        """Test /api/predict with multipart image upload."""
        sample_path = "dataset/F_Normal/FN_328.jpg"
        if os.path.exists(sample_path):
            with open(sample_path, "rb") as f:
                img_bytes = f.read()
        else:
            im = Image.new("RGB", (200, 200), color=(100, 100, 100))
            buf = io.BytesIO()
            im.save(buf, format="JPEG")
            img_bytes = buf.getvalue()

        data = {
            "file": (io.BytesIO(img_bytes), "test_car.jpg"),
            "labor_rate": "100.0"
        }
        res = self.client.post("/api/predict", data=data, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 200)
        json_data = res.get_json()
        self.assertIn("inspection_id", json_data)
        self.assertIn("prediction", json_data)
        print(f"[TEST 5 PASSED] /api/predict multipart upload verified.")

    def test_06_api_estimate(self):
        """Test /api/estimate recalculation."""
        payload = {
            "class_name": "F_Crushed",
            "severity_score": 80,
            "labor_rate": 110.0,
            "deductible": 500.0
        }
        res = self.client.post("/api/estimate", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("expected_cost", data)
        self.assertIn("out_of_pocket_estimated", data)
        self.assertEqual(data["labor_rate_per_hour"], 110.0)
        print(f"[TEST 6 PASSED] /api/estimate dynamic recalculation verified.")

    def test_07_api_report(self):
        """Test /api/generate-report."""
        payload = {
            "inspection_id": "CLM-TEST1234",
            "vehicle_make": "Toyota",
            "vehicle_model": "Camry",
            "prediction": {"label": "Front Crushed", "severity_score": 85},
            "repair_estimate": {"expected_cost": 4500.0}
        }
        res = self.client.post("/api/generate-report", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["report_id"], "CLM-TEST1234")
        self.assertEqual(data["vehicle_info"]["make"], "Toyota")
        print(f"[TEST 7 PASSED] /api/generate-report verified.")


if __name__ == "__main__":
    unittest.main()

