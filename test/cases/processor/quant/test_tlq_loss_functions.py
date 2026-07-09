#!/usr/bin/env python
# -*- coding: UTF-8 -*-
import torch

from msmodelslim.processor.quant.trainable_linear_quant.tlq_utils.loss_functions import (
    _L1_LOSS,
    custom_outlier_loss,
    get_elementwise_loss_fn,
    l1_elementwise_loss,
    loss_tensor_pairs,
    masked_mean_loss,
)
from msmodelslim.processor.quant.trainable_linear_quant.data_handler import DefaultTLQBlockDataHandler


def test_custom_outlier_loss_uses_l1_base():
    output = torch.randn(2, 4, 8)
    target = torch.randn(2, 4, 8)
    got = custom_outlier_loss(output, target, _L1_LOSS)
    mean_out = torch.mean(target, dim=1, keepdim=True)
    std_out = torch.std(target - mean_out, dim=1, keepdim=True)
    mask = torch.abs(target - mean_out) < (3 * std_out)
    expected = 0.3 * _L1_LOSS(output, target) + 0.7 * _L1_LOSS(
        output * mask, target * mask
    )
    assert torch.allclose(got, expected)


def test_masked_mean_loss():
    loss = torch.ones(2, 3, 4)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    value = masked_mean_loss(loss, mask)
    assert value.item() == 1.0


def test_loss_tensor_pairs_single_and_tuple():
    handler = DefaultTLQBlockDataHandler()
    tensor = torch.randn(2, 3, 4)
    pairs = loss_tensor_pairs(handler, tensor, tensor)
    assert len(pairs) == 1
    assert pairs[0][0] is tensor

    out_tuple = (tensor, tensor + 1.0)
    tgt_tuple = (tensor, tensor + 1.0)
    pairs = loss_tensor_pairs(handler, out_tuple, tgt_tuple)
    assert len(pairs) == 2


def test_get_elementwise_loss_fn_l1():
    output = torch.tensor([0.0, 2.0])
    target = torch.tensor([1.0, 1.0])
    fn = get_elementwise_loss_fn("l1")
    assert torch.allclose(fn(output, target), l1_elementwise_loss(output, target))


def test_get_elementwise_loss_fn_custom_outlier():
    output = torch.randn(2, 4, 8)
    target = torch.randn(2, 4, 8)
    fn = get_elementwise_loss_fn("custom_outlier")
    assert torch.allclose(fn(output, target), custom_outlier_loss(output, target, _L1_LOSS))
