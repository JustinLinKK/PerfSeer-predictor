"""Regression tests for fast, shape-only source graph conversion."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import converter  # noqa: E402


SOURCE = """\
import torch.nn as nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flat = nn.Flatten()
        self.head = nn.Linear(4, 2)

    def forward(self, x):
        return self.head(self.flat(self.pool(self.conv(x))))
"""


def test_supported_model_converts_without_materializing_cpu_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """A supported model should not do a real CPU forward just to learn shapes."""

    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / ".cache") as tmp:
        path = Path(tmp) / "net.py"
        path.write_text(SOURCE)
        original_zeros = torch.zeros

        def reject_cpu_input(*args, **kwargs):
            if args and tuple(args[0]) == (2, 3, 16, 16) and str(kwargs.get("device", "cpu")) == "cpu":
                raise AssertionError("CPU example input was materialized")
            return original_zeros(*args, **kwargs)

        monkeypatch.setattr(torch, "zeros", reject_cpu_input)
        graph = converter.convert_source_to_networkx(
            converter.SourceModelSpec(source_path=path, entry="Net", input_shapes=((2, 3, 16, 16),))
        )

    assert graph.number_of_nodes() == 4
    assert graph.number_of_edges() == 3


def test_meta_unsupported_model_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing meta kernel must not silently lose predictor coverage."""

    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / ".cache") as tmp:
        path = Path(tmp) / "net.py"
        path.write_text(SOURCE)
        original_propagate = converter.ShapeProp.propagate

        def reject_meta(self, *args):
            if args[0].device.type == "meta":
                raise NotImplementedError("representative unsupported meta kernel")
            return original_propagate(self, *args)

        monkeypatch.setattr(converter.ShapeProp, "propagate", reject_meta)
        graph = converter.convert_source_to_networkx(
            converter.SourceModelSpec(source_path=path, entry="Net", input_shapes=((2, 3, 16, 16),))
        )

    assert graph.number_of_nodes() == 4
    assert graph.number_of_edges() == 3


def test_timm_vit_default_boolean_attention_argument_is_concrete() -> None:
    """A one-input ViT backbone must not proxy its unused Boolean default."""

    pytest.importorskip("timm")
    source = (
        "import timm\n"
        "def lightning_backbone():\n"
        "    return timm.create_model('vit_base_patch32_clip_224.openai', "
        "pretrained=False, num_classes=0)\n"
    )
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / ".cache") as tmp:
        path = Path(tmp) / "vit.py"
        path.write_text(source)
        graph = converter.convert_source_to_networkx(
            converter.SourceModelSpec(
                source_path=path,
                entry="lightning_backbone",
                input_shapes=((1, 3, 224, 224),),
            )
        )

    assert graph.number_of_nodes() > 0
