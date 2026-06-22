# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2025, Huawei Technologies Co., Ltd. All rights reserved.
# pylint: disable=redefined-builtin,consider-using-in,abstract-method,arguments-differ

import math

import torch


class LsqBinaryTernaryExtension(torch.autograd.Function):
    """Modified from Learned Step-size Quantization (https://arxiv.org/abs/1902.08153)."""

    @staticmethod
    def forward(ctx, input, alpha, num_bits, layerwise):
        ctx.num_bits = num_bits
        if num_bits >= 16:
            return input
        if num_bits == 1 or num_bits == 0:
            qn = -1
            qp = 1
        else:
            qn = -(2 ** (num_bits - 1))
            qp = 2 ** (num_bits - 1) - 1

        eps = torch.tensor(0.00001, device=alpha.device).float()
        alpha = torch.where(alpha > eps, alpha, eps)

        grad_scale = 1.0 / math.sqrt(input.numel()) if not qp else 1.0 / math.sqrt(input.numel() * qp)
        ctx.save_for_backward(input, alpha)
        ctx.other = grad_scale, qn, qp, layerwise
        if num_bits == 1:
            q_w = input.sign()
        else:
            q_w = (input / alpha).round().clamp(qn, qp)
        return q_w * alpha

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.num_bits >= 16:
            return grad_output, None, None, None

        input_, alpha = ctx.saved_tensors
        grad_scale, qn, qp, layerwise = ctx.other
        q_w = input_ / alpha
        indicate_small = (q_w < qn).float()
        indicate_big = (q_w > qp).float()
        indicate_middle = 1.0 - indicate_small - indicate_big
        if ctx.num_bits == 1:
            if layerwise:
                grad_alpha = ((input_.sign()) * grad_output * grad_scale).sum().unsqueeze(dim=0)
            else:
                grad_alpha = (input_.sign()) * grad_output * grad_scale
                grad_alpha = torch.sum(grad_alpha, dim=-1, keepdim=True)
        else:
            grad_alpha_raw = (
                (indicate_small * qn + indicate_big * qp + indicate_middle * (-q_w + q_w.round()))
                * grad_output
                * grad_scale
            )
            if layerwise:
                grad_alpha = grad_alpha_raw.sum().unsqueeze(dim=0)
            else:
                grad_alpha = torch.sum(grad_alpha_raw, dim=-1, keepdim=True)

        grad_input = indicate_middle * grad_output
        return grad_input, grad_alpha, None, None


class StretchedElasticQuant(torch.autograd.Function):
    """Modified from Learned Step-size Quantization (https://arxiv.org/abs/1902.08153)."""

    @staticmethod
    def forward(ctx, input, alpha, num_bits, layerwise):
        ctx.num_bits = num_bits
        if num_bits >= 16:
            return input
        if num_bits == 1 or num_bits == 0:
            qn = -1
            qp = 1
        else:
            qn = -(2 ** (num_bits - 1))
            qp = 2 ** (num_bits - 1) - 1

        eps = torch.tensor(0.00001, device=alpha.device).float()
        alpha = torch.where(alpha > eps, alpha, eps)

        grad_scale = 1.0 / math.sqrt(input.numel()) if not qp else 1.0 / math.sqrt(input.numel() * qp)
        ctx.save_for_backward(input, alpha)
        clip_val = 1 - 1e-2
        if num_bits == 0:
            n_levels = 1.5
            shift = 0
        else:
            n_levels = 2 ** (num_bits - 1)
            shift = 0.5
        qp = (n_levels - shift) / n_levels
        qn = -qp
        ctx.other = grad_scale, qn, qp, layerwise
        if num_bits == 1:
            q_w = input.sign()
        else:
            q_w = (torch.round(torch.clamp(input / alpha, -clip_val, clip_val) * n_levels - shift) + shift) / n_levels
        return q_w * alpha

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.num_bits >= 16:
            return grad_output, None, None, None

        input_, alpha = ctx.saved_tensors
        grad_scale, qn, qp, layerwise = ctx.other
        q_w = input_ / alpha
        clip_val = 1 - 1e-2
        if ctx.num_bits == 0:
            n_levels = 1.5
            shift = 0
        else:
            n_levels = 2 ** (ctx.num_bits - 1)
            shift = 0.5
        indicate_small = (q_w < -clip_val).float()
        indicate_big = (q_w > clip_val).float()
        indicate_middle = 1.0 - indicate_small - indicate_big
        if ctx.num_bits == 1:
            if layerwise:
                grad_alpha = ((input_.sign()) * grad_output * grad_scale).sum().unsqueeze(dim=0)
            else:
                grad_alpha = (input_.sign()) * grad_output * grad_scale
                grad_alpha = torch.sum(grad_alpha, dim=-1, keepdim=True)
        else:
            quantized_q_w = (torch.round(torch.clamp(q_w, -clip_val, clip_val) * n_levels - shift) + shift) / n_levels
            grad_alpha_raw = (
                (indicate_small * qn + indicate_big * qp + indicate_middle * (-q_w + quantized_q_w))
                * grad_output
                * grad_scale
            )
            if layerwise:
                grad_alpha = grad_alpha_raw.sum().unsqueeze(dim=0)
            else:
                grad_alpha = torch.sum(grad_alpha_raw, dim=-1, keepdim=True)

        grad_input = indicate_middle * grad_output
        return grad_input, grad_alpha, None, None
