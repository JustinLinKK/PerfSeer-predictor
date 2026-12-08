"""Regression test for out-of-distribution constant training features."""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict  # noqa: E402


def test_source_encoding_keeps_training_constant_features_at_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A feature never varied in training must not explode at inference."""

    graph = nx.DiGraph()
    graph.add_node(
        "conv",
        feature={
            "type": "Conv",
            "args": {},
            "flops": 1_000_000_000,
            "arith_intensity": 10.0,
            "memory_info": {
                "weight_size": 4,
                "input_size": 4,
                "output_size": 4,
                "bytes": 4,
                "rank": 4,
            },
        },
    )
    monkeypatch.setattr(predict, "convert_source_to_networkx", lambda spec: graph)

    predictor = predict.SeerPredictor.__new__(predict.SeerPredictor)
    x_std = np.ones(30, dtype=np.float32)
    x_std[[11, 12, 13, 14]] = 1e-6
    g_std = np.ones(36, dtype=np.float32)
    g_std[[3, 4, 5]] = 1e-6
    predictor.stats = {
        "x_mean": np.zeros(30, dtype=np.float32),
        "x_std": x_std,
        "e_mean": np.zeros(3, dtype=np.float32),
        "e_std": np.ones(3, dtype=np.float32),
        "g_mean": np.zeros(36, dtype=np.float32),
        "g_std": g_std,
    }

    x, _, _, u, _ = predictor.encode_source("unused.py", "Net", [[1, 3, 2, 2]], "fp32_ieee")

    assert np.all(x[:, 23 + np.array([11, 12, 13, 14])] == 0)
    assert np.all(u[:, [3, 4, 5]] == 0)
    assert x[0, 23 + 15] > 0  # The nonconstant memory feature is retained.
