#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import unittest

import torch
from torch import nn

from msmodelslim.core.graph.subgraph_type import NonFusionSubgraph
from msmodelslim.ir.non_fusion_smooth_quant_ir import NonFusionSmoothQuantHookIR
from msmodelslim.processor.quant.trainable_linear_quant.tlq_utils.train_ops.trainable_smooth import (
    TrainableSmoothOp,
    get_non_fusion_smooth_hook_scales,
    remove_non_fusion_smooth_hooks,
)


def _register_hook(linear: nn.Linear, scales: torch.Tensor) -> None:
    hook_ir = NonFusionSmoothQuantHookIR(scales)
    hook_handle = linear.register_forward_pre_hook(hook_ir)
    hook_ir.set_hook_handle(hook_handle)


class TestNonFusionSmoothHooks(unittest.TestCase):
    def test_remove_non_fusion_smooth_hooks(self):
        linear = nn.Linear(4, 2)
        _register_hook(linear, torch.ones(4))

        removed = remove_non_fusion_smooth_hooks(linear)

        self.assertEqual(removed, 1)
        self.assertEqual(len(linear._forward_pre_hooks), 0)

    def test_get_non_fusion_smooth_hook_scales(self):
        linear = nn.Linear(4, 2)
        scales = torch.tensor([1.0, 2.0, 3.0, 4.0])
        _register_hook(linear, scales)

        found = get_non_fusion_smooth_hook_scales(linear)

        self.assertIsNotNone(found)
        torch.testing.assert_close(found, scales)


class TestTrainableSmoothNonFusionFinalize(unittest.TestCase):
    def _make_op(self, linear: nn.Linear) -> TrainableSmoothOp:
        subgraph = NonFusionSubgraph(linears=[linear], linear_names=["fc"])
        op = object.__new__(TrainableSmoothOp)
        op.subgraph = subgraph
        op.subgraph_type = "non-fusion"
        op.target_modules = {}
        return op

    def test_fuse_non_fusion_without_prior_hook_registers_s_t(self):
        linear = nn.Linear(4, 2)
        op = self._make_op(linear)

        op._fuse_non_fusion_activation(torch.tensor([2.0, 2.0, 2.0, 2.0]))

        hooks = [h for h in linear._forward_pre_hooks.values() if isinstance(h, NonFusionSmoothQuantHookIR)]
        self.assertEqual(len(hooks), 1)
        torch.testing.assert_close(hooks[0].scales, torch.tensor([2.0, 2.0, 2.0, 2.0]))

        x = torch.tensor([[2.0, 4.0, 2.0, 4.0]])
        out = hooks[0](linear, (x,))[0]
        torch.testing.assert_close(out, torch.tensor([[1.0, 2.0, 1.0, 2.0]]))

    def test_fuse_non_fusion_merges_prior_s_o_with_s_t(self):
        linear = nn.Linear(4, 2)
        s_o = torch.tensor([4.0, 4.0, 4.0, 4.0])
        _register_hook(linear, s_o)
        op = self._make_op(linear)

        op._fuse_non_fusion_activation(torch.tensor([2.0, 2.0, 2.0, 2.0]))

        hooks = [h for h in linear._forward_pre_hooks.values() if isinstance(h, NonFusionSmoothQuantHookIR)]
        self.assertEqual(len(hooks), 1)
        torch.testing.assert_close(hooks[0].scales, torch.tensor([2.0, 2.0, 2.0, 2.0]))


class TestTrainableSmoothActForward(unittest.TestCase):
    def test_apply_forward_act_smooth_multiplies_scale(self):
        op = object.__new__(TrainableSmoothOp)
        op.subgraph_type = "non-fusion"
        op._smooth_scale = nn.Parameter(torch.tensor([2.0, 3.0, 4.0, 5.0], dtype=torch.float32))
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

        y = op.apply_forward_act_smooth(x)

        torch.testing.assert_close(y, torch.tensor([[2.0, 6.0, 12.0, 20.0]]))

    def test_oasq_hook_plus_act_smooth_matches_float_linear(self):
        """(x/s_o)×s_t 与 (W·s_o)/s_t 在 float 下等价于 x@W。"""
        linear = nn.Linear(4, 2, bias=False)
        linear.weight.data = torch.arange(8, dtype=torch.float32).view(2, 4)

        s_o = torch.tensor([2.0, 2.0, 2.0, 2.0])
        s_t = torch.tensor([4.0, 4.0, 4.0, 4.0])
        x = torch.tensor([[8.0, 8.0, 8.0, 8.0]])

        y_ref = x @ linear.weight.t()

        x_after_hook = x / s_o
        op = object.__new__(TrainableSmoothOp)
        op.subgraph_type = "non-fusion"
        op._smooth_scale = nn.Parameter(s_t.clone())
        x_act = op.apply_forward_act_smooth(x_after_hook)
        w_eff = linear.weight * s_o.unsqueeze(0) / s_t.unsqueeze(0)
        y_smooth = x_act @ w_eff.t()

        torch.testing.assert_close(y_smooth, y_ref)

    def test_finalize_hook_matches_training_act_path(self):
        """部署 hook s_o/s_t 与训练期 (x/s_o)×s_t 一致。"""
        s_o = torch.tensor([4.0, 4.0, 4.0, 4.0])
        s_t = torch.tensor([2.0, 2.0, 2.0, 2.0])
        x = torch.tensor([[8.0, 8.0, 8.0, 8.0]])

        x_train = (x / s_o) * s_t
        merged = s_o / s_t
        x_deploy = x / merged
        torch.testing.assert_close(x_deploy, x_train)


if __name__ == "__main__":
    unittest.main()
