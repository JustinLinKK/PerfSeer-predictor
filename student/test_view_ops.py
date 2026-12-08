"""Zero-compute tensor-view operations used by transformer backbones."""

import unittest

import torch
from torch import nn
from torch.nn import functional as F
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp

from converter import _fx_to_networkx


class ViewOperationTests(unittest.TestCase):
    def test_unbind_is_a_view_not_an_unsupported_compute_op(self):
        class Model(nn.Module):
            def forward(self, x):
                left, right = x.unbind(dim=1)
                return left + right

        traced = symbolic_trace(Model())
        ShapeProp(traced).propagate(torch.randn(2, 2, 8))
        graph = _fx_to_networkx(traced)
        self.assertTrue(any(node["feature"]["type"] == "Add" for _, node in graph.nodes(data=True)))

    def test_expand_preserves_the_producer_edge_without_a_compute_node(self):
        class Model(nn.Module):
            def forward(self, x, y):
                return x.relu().expand(2, 3) + y

        traced = symbolic_trace(Model())
        ShapeProp(traced).propagate(torch.randn(1, 3), torch.randn(2, 3))
        graph = _fx_to_networkx(traced)
        self.assertEqual([node["feature"]["type"] for _, node in graph.nodes(data=True)], ["Relu", "Add"])
        self.assertEqual(list(graph.edges()), [(0, 1)])

    def test_scaled_dot_product_attention_is_counted_without_projection_flops(self):
        class Model(nn.Module):
            def forward(self, x):
                q = x.relu()
                return F.scaled_dot_product_attention(q, q, q)

        traced = symbolic_trace(Model())
        ShapeProp(traced).propagate(torch.randn(1, 2, 4, 8))
        graph = _fx_to_networkx(traced)
        self.assertEqual([node["feature"]["type"] for _, node in graph.nodes(data=True)], ["Relu", "Attention"])
        self.assertEqual(graph.nodes[1]["feature"]["flops"], 1024)
        self.assertEqual(list(graph.edges()), [(0, 1)])

    def test_softmax_module_is_classified(self):
        traced = symbolic_trace(nn.Softmax(dim=-1))
        ShapeProp(traced).propagate(torch.randn(2, 8))
        graph = _fx_to_networkx(traced)
        self.assertTrue(any(node["feature"]["type"] == "Softmax" for _, node in graph.nodes(data=True)))

    def test_roll_data_reordering_is_counted_as_transpose_family(self):
        class Model(nn.Module):
            def forward(self, x):
                return torch.roll(x, shifts=1, dims=1)

        traced = symbolic_trace(Model())
        ShapeProp(traced).propagate(torch.randn(2, 8))
        graph = _fx_to_networkx(traced)
        self.assertTrue(any(node["feature"]["type"] == "Transpose" for _, node in graph.nodes(data=True)))

    def test_torchvision_stochastic_depth_is_a_passthrough_like_dropout(self):
        from torchvision.ops import StochasticDepth

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.drop = StochasticDepth(p=0.2, mode="row")

            def forward(self, x):
                return self.drop(x) + 1

        traced = symbolic_trace(Model())
        ShapeProp(traced).propagate(torch.randn(2, 8))
        graph = _fx_to_networkx(traced)
        self.assertEqual([node["feature"]["type"] for _, node in graph.nodes(data=True)], ["Add"])


if __name__ == "__main__":
    unittest.main()
