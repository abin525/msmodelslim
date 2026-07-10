#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Block finalize: load best params, unwrap wrappers, export fake-quant IR."""

from __future__ import annotations

from typing import List, Tuple, Union

import torch
from torch import nn

import msmodelslim.ir as qir
from msmodelslim.ir.qal import QDType, QParam, QStorage, QScheme
from msmodelslim.utils.logging import get_logger

from ..config.layer_keys import linear_layer_qconfig_key
from ..engine.wrapper import TrainableLinearQuantWrapper
from ..session.context import BlockTLQContext

_MX_QDTYPES = frozenset({QDType.MXFP4, QDType.MXFP8})


def resolve_per_block_size(w_q_scheme: QScheme, group_size: int) -> int:
    """Return block/group size for scale expansion, or -1 if not applicable."""
    if w_q_scheme.dtype in _MX_QDTYPES:
        return w_q_scheme.dtype.mx_finfo.block_size
    if group_size > 0:
        return group_size
    return -1


def create_fake_quantizer(orig_layer: torch.nn.Linear) -> qir.AutoFakeQuantLinear:
    w_q_scheme: QScheme = orig_layer.weight_qconfig.to_scheme()
    group_size = orig_layer.weight_qconfig.ext.get("group_size", -1)

    weight = orig_layer.weight
    out_features, in_features = weight.shape[0], weight.shape[1]
    block_size = resolve_per_block_size(w_q_scheme, group_size)
    scale = torch.tensor(orig_layer.scale)
    offset = torch.tensor(orig_layer.zp)
    if block_size is not None and block_size > 0 and scale.numel() == out_features:
        n_blocks = (in_features + block_size - 1) // block_size
        scale = scale.reshape(out_features, 1).expand(out_features, n_blocks).contiguous()
        offset = offset.reshape(out_features, 1).expand(out_features, n_blocks).contiguous()
    else:
        scale = scale.reshape(out_features, -1).squeeze(1)
        offset = offset.reshape(out_features, -1).squeeze(1)

    get_logger().debug(
        "Creating fake quantizer: block_size=%s, scale_shape=%s, offset_shape=%s",
        block_size,
        scale.shape,
        offset.shape,
    )

    w_q_param = QParam(
        scheme=w_q_scheme,
        ext={
            "scale": scale,
            "offset": offset,
            "group_size": group_size,
            "axes": -1,
        },
    )
    x_q_scheme: QScheme = orig_layer.act_qconfig.to_scheme()
    x_q_param = QParam(scheme=x_q_scheme, ext={"axes": -1})
    w_q = QStorage(dtype=w_q_scheme.dtype, value=weight)

    get_logger().debug(
        "Fake quantizer parameters: weight_scheme=%s, activation_scheme=%s",
        w_q_scheme,
        x_q_scheme,
    )

    return qir.AutoFakeQuantLinear.create(x_q_param, w_q_param, w_q, orig_layer.bias)


def apply_hook_ir_to_fake_quantizer(
    orig_layer: nn.Linear,
    fake_quantizer: qir.AutoFakeQuantLinear,
) -> Tuple[qir.AutoFakeQuantLinear, int]:
    hook_count = 0
    result = fake_quantizer
    for hook in list(orig_layer._forward_pre_hooks.values()):
        if isinstance(hook, qir.HookIR):
            result = hook.wrapper_module(result)
            hook_count += 1
    return result, hook_count


class BlockFinalizer:
    """Finalize a quantized block after training."""

    def __init__(self, device: Union[str, torch.device]) -> None:
        self._device = device

    @torch.no_grad()
    def finalize(
        self,
        block_name: str,
        block: nn.Module,
        ctx: BlockTLQContext,
    ) -> int:
        ops = list(ctx.require_ops())
        for op in ops:
            op.load_best_params()

        unwrapped: List[Tuple[str, str, nn.Linear]] = []
        for n, m in block.named_modules():
            if not isinstance(m, TrainableLinearQuantWrapper):
                continue
            layer_key = m.layer_path or linear_layer_qconfig_key(block_name, n, m)
            get_logger().debug("Unwrapping layer '%s'", layer_key)
            m.unwrapper()
            unwrapped.append((n, layer_key, m.orig_layer))

        for op in ops:
            op.unbind()

        unwrapped_count = 0
        for n, layer_key, orig_layer in unwrapped:
            with torch.device(device=self._device):
                fake_quantizer = create_fake_quantizer(orig_layer)
                fake_quantizer, hook_count = apply_hook_ir_to_fake_quantizer(
                    orig_layer,
                    fake_quantizer,
                )
                if hook_count > 0:
                    get_logger().debug(
                        "Applied %d hooks to layer '%s'",
                        hook_count,
                        layer_key,
                    )
                block.set_submodule(n, fake_quantizer)
                unwrapped_count += 1

        get_logger().info("Fused and unwrapped %d layers", unwrapped_count)
        return unwrapped_count


__all__ = [
    "BlockFinalizer",
    "apply_hook_ir_to_fake_quantizer",
    "create_fake_quantizer",
    "resolve_per_block_size",
]
