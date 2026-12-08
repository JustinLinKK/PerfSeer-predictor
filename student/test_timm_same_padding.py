"""A generated Petfinder backbone with timm's dynamic SAME padding stays traceable."""

from pathlib import Path

import pytest

from converter import SourceModelSpec, convert_source_to_networkx


def test_real_timm_efficientnet_dynamic_same_padding_is_predicted(tmp_path: Path) -> None:
    pytest.importorskip("timm")
    source = tmp_path / "backbone.py"
    source.write_text(
        "import timm\n"
        "def lightning_backbone():\n"
        "    return timm.create_model(\"tf_efficientnet_b0_ns\", "
        "pretrained=False, num_classes=0)\n",
        encoding="utf-8",
    )

    graph = convert_source_to_networkx(SourceModelSpec(
        source_path=source,
        entry="lightning_backbone",
        input_shapes=[[2, 3, 224, 224]],
    ))

    types = [node["feature"]["type"] for _, node in graph.nodes(data=True)]
    assert types.count("Conv") >= 2
    assert "DepthwiseConv" in types
    assert any(
        node["feature"]["memory_info"].get("output_w") == 112
        for _, node in graph.nodes(data=True)
    )
