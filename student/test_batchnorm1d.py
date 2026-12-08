"""Regression test for a common generated-model normalization layer."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from predict import SeerPredictor


class BatchNorm1dPredictionTest(unittest.TestCase):
    def test_pretrained_a10_predictor_accepts_batchnorm1d(self) -> None:
        source = """
import torch.nn as nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 1)
        )

    def forward(self, x):
        return self.layers(x)
"""
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.py"
            model_path.write_text(source, encoding="utf-8")
            artifact = Path(__file__).with_name("student_A10.pt")
            prediction = SeerPredictor(artifact).predict_source(
                model_path, "Net", [[2, 4]], "fp32_ieee"
            )
        self.assertEqual(
            set(prediction),
            {"train_util", "train_mem", "train_time", "infer_util", "infer_mem", "infer_time"},
        )
        self.assertTrue(all(math.isfinite(value) and value >= 0 for value in prediction.values()))


if __name__ == "__main__":
    unittest.main()
