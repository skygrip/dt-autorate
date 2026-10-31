"""
Automated Verification & Integration Test Suite for dt-autorate.

Tests core backend logic, sigmoid leveling, star calculations, dataset loaders,
and end-to-end backend CLI execution on sample image fixtures.
"""

import json
import os
import sys
import tempfile
import unittest

from PIL import Image

# Ensure src is in python path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from dt_rater_backend import (
    CALIBRATION_GATE,
    SimpleBatchDataset,
    calculate_stars,
    get_device,
    leveled_sigmoid,
    main as backend_main,
)
from utils.analyze import calculate_calibration, print_terminal_report


class TestScoreConversion(unittest.TestCase):
    """Unit tests for calibration curves and star conversion logic."""

    def test_calculate_stars(self):
        """Test strict 1-5 star rating threshold cutoffs."""
        self.assertEqual(calculate_stars(0.85), 5)
        self.assertEqual(calculate_stars(0.78), 5)
        self.assertEqual(calculate_stars(0.65), 4)
        self.assertEqual(calculate_stars(0.45), 3)
        self.assertEqual(calculate_stars(0.25), 2)
        self.assertEqual(calculate_stars(0.10), 1)
        self.assertEqual(calculate_stars(0.05), 1)  # Strictly >= 1 star

    def test_leveled_sigmoid_bounds(self):
        """Test sigmoid leveling function behavior at boundaries."""
        min_b, max_b = 0.1, 0.9
        mid, stretch = 0.5, 4.0

        # Below min should be bounded and leveled smoothly
        val_low = leveled_sigmoid(0.0, min_b, max_b, mid, stretch)
        self.assertGreaterEqual(val_low, 0.0)
        self.assertLessEqual(val_low, 1.0)

        # Mid point
        val_mid = leveled_sigmoid(0.5, min_b, max_b, mid, stretch)
        self.assertAlmostEqual(val_mid, 0.5, delta=0.05)

        # Above max
        val_high = leveled_sigmoid(1.0, min_b, max_b, mid, stretch)
        self.assertGreaterEqual(val_high, 0.0)
        self.assertLessEqual(val_high, 1.0)

    def test_zero_denominator_sigmoid(self):
        """Test division by zero protection in leveled_sigmoid."""
        self.assertEqual(leveled_sigmoid(0.5, 0.5, 0.5, 0.5, 4.0), 0.5)


class TestDeviceSelection(unittest.TestCase):
    """Unit tests for device selection and CUDA fallback."""

    def test_get_device_returns_valid_device(self):
        """Ensure get_device returns torch.device('cuda') or torch.device('cpu')."""
        device = get_device()
        self.assertIn(device.type, ["cuda", "cpu"])


class TestDatasetLoader(unittest.TestCase):
    """Unit tests for SimpleBatchDataset image processing."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.img_path = os.path.join(self.temp_dir.name, "test_img.jpg")
        # Create a simple test image
        img = Image.new("RGB", (800, 600), color=(128, 64, 32))
        img.save(self.img_path, "JPEG")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_dataset_item_loading(self):
        dataset = SimpleBatchDataset([self.img_path], target_size=1200)
        self.assertEqual(len(dataset), 1)

        tensor, path, phash, dhash, error = dataset[0]
        self.assertFalse(error)
        self.assertEqual(path, self.img_path)
        self.assertIsNotNone(phash)
        self.assertIsNotNone(dhash)
        self.assertEqual(tensor.shape[0], 3)
        self.assertEqual(max(tensor.shape[1], tensor.shape[2]), 1200)


class TestAnalyzeUtils(unittest.TestCase):
    """Unit tests for analysis utility functions."""

    def test_calculate_calibration(self):
        scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        low, high, mid, stretch = calculate_calibration(scores)
        self.assertLess(low, high)
        self.assertEqual(mid, 0.5)
        self.assertEqual(stretch, 6.0)

    def test_calculate_calibration_empty(self):
        low, high, mid, stretch = calculate_calibration([])
        self.assertEqual((low, high, mid, stretch), (0.0, 1.0, 0.5, 6.0))


class TestBackendIntegration(unittest.TestCase):
    """Integration test running backend inference on sample fixtures."""

    def test_main_cli_execution(self):
        fixtures_dir = os.path.join(ROOT_DIR, "tests", "fixtures")
        self.assertTrue(os.path.exists(fixtures_dir), "Fixtures directory missing")

        sample_files = [
            os.path.join(fixtures_dir, f)
            for f in os.listdir(fixtures_dir)
            if f.endswith(".jpg")
        ][:2]  # Limit to 2 sample images for fast test execution
        self.assertTrue(len(sample_files) >= 1, "No sample images in fixtures")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_json = os.path.join(temp_dir, "results.json")

            sys.argv = [
                "dt_rater_backend.py",
                *sample_files,
                "--out_json",
                out_json,
                "--workers",
                "0",
            ]

            backend_main()

            self.assertTrue(os.path.exists(out_json), "Output JSON was not created")

            with open(out_json, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.assertGreaterEqual(len(data), 1)
            for filename, record in data.items():
                self.assertIn("score", record)
                self.assertIn("rating", record)
                self.assertIn("phash", record)
                self.assertIn("dhash", record)
                self.assertGreaterEqual(record["rating"], 1)
                self.assertLessEqual(record["rating"], 5)


if __name__ == "__main__":
    unittest.main()
