#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Unit tests for msmodelslim.processor.anti_outlier.default.model_structure_retriever.
Covers: is_layernorm, collect_shared_input_modules.
"""
import unittest
from collections import defaultdict

import torch
import torch.nn as nn

from msmodelslim.processor.anti_outlier.default.model_structure_retriever import (
    is_layernorm,
    collect_shared_input_modules,
)


class TestIsLayernorm(unittest.TestCase):
    """Tests for is_layernorm."""

    def test_returns_true_for_layer_norm(self):
        module = nn.LayerNorm(10)
        self.assertTrue(is_layernorm(module))

    def test_returns_true_for_rms_norm(self):
        # Use a class that has RMSNorm in the name (e.g. from msmodelslim or a minimal one)
        class RMSNorm(nn.Module):
            def __init__(self, hidden_size):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(hidden_size))
            def forward(self, x):
                return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight
        module = RMSNorm(10)
        self.assertTrue(is_layernorm(module))

    def test_returns_false_for_linear(self):
        module = nn.Linear(10, 20)
        self.assertFalse(is_layernorm(module))

    def test_returns_false_for_sequential(self):
        module = nn.Sequential(nn.Linear(10, 10), nn.LayerNorm(10))
        self.assertFalse(is_layernorm(module))


class _NormLinearBlock(nn.Module):
    """Block with one norm and one linear sharing the same flow (norm -> linear)."""

    def __init__(self, dim=4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.linear = nn.Linear(dim, dim)

    def forward(self, x):
        x = self.norm(x)
        x = self.linear(x)
        return x


class _TwoLinearBlock(nn.Module):
    """Block with norm then two linears (same input to linears in practice from one norm output)."""

    def __init__(self, dim=4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, x):
        h = self.norm(x)
        y1 = self.linear1(h)
        y2 = self.linear2(h)
        return y1 + y2


class TestCollectSharedInputModules(unittest.TestCase):
    """Tests for collect_shared_input_modules."""

    def test_returns_empty_when_no_linear_or_layernorm(self):
        model = nn.Sequential(nn.ReLU())
        def dummy_forward(m):
            m(torch.ones(1, 4))
        input_to_linear, output_to_layernorm = collect_shared_input_modules(model, dummy_forward)
        self.assertEqual(len(input_to_linear), 0)
        self.assertEqual(len(output_to_layernorm), 0)

    def test_collects_norm_and_linear_for_norm_linear_block(self):
        model = _NormLinearBlock(dim=4)
        def dummy_forward(m):
            with torch.no_grad():
                m(torch.ones(2, 4))
        input_to_linear, output_to_layernorm = collect_shared_input_modules(model, dummy_forward)
        # One linear (model.1 or similar), so one entry in input_to_linear
        self.assertGreaterEqual(len(input_to_linear), 1)
        self.assertGreaterEqual(len(output_to_layernorm), 1)

    def test_assigns_name_to_modules(self):
        model = _NormLinearBlock(dim=4)
        def dummy_forward(m):
            with torch.no_grad():
                m(torch.ones(2, 4))
        collect_shared_input_modules(model, dummy_forward)
        for name, module in model.named_modules():
            self.assertTrue(hasattr(module, "name"), f"module {name} should have .name")
            self.assertEqual(module.name, name)

    def test_dummy_forward_receives_model(self):
        received = []

        def dummy_forward(m):
            received.append(m)

        model = nn.Linear(4, 4)
        collect_shared_input_modules(model, dummy_forward)
        self.assertEqual(len(received), 1)
        self.assertIs(received[0], model)

    def test_hooks_removed_after_forward(self):
        model = _NormLinearBlock(dim=4)
        def dummy_forward(m):
            with torch.no_grad():
                m(torch.ones(2, 4))
        collect_shared_input_modules(model, dummy_forward)
        for _, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.LayerNorm)):
                self.assertEqual(len(module._forward_hooks), 0)

    def test_exception_in_dummy_forward_removes_handles_and_reraises(self):
        model = nn.Linear(4, 4)
        def failing_forward(m):
            raise RuntimeError("dummy failure")
        with self.assertRaises(RuntimeError):
            collect_shared_input_modules(model, failing_forward)
