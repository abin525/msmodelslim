#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Block finalize: load best params, unwrap wrappers, export fake-quant IR."""

from __future__ import annotations

from typing import List, Tuple, Union

import torch
from torch import nn

from msmodelslim.processor.trainable_linear_quant.bootstrap.paths import iter_block_prefixed_modules
from msmodelslim.processor.trainable_linear_quant.core.export.ir import (
    apply_hook_ir_to_fake_quantizer,
    create_fake_quantizer,
)
from msmodelslim.processor.trainable_linear_quant.core.quant.wrapper import TrainableLinearQuantWrapper
from msmodelslim.processor.trainable_linear_quant.pipeline.runtime.context import BlockTLQContext
from msmodelslim.utils.logging import get_logger


@torch.no_grad()
def finalize_block(
    block_name: str,
    block: nn.Module,
    ctx: BlockTLQContext,
    *,
    model: nn.Module,
    device: Union[str, torch.device],
) -> int:
    """Load best params, unwrap wrappers, and export fake-quant IR for one block."""
    ops = list(ctx.require_ops())
    for op in ops:
        op.load_best_params()

    unwrapped: List[Tuple[str, nn.Linear]] = []
    for layer_name, m in iter_block_prefixed_modules(block, block_name):
        if not isinstance(m, TrainableLinearQuantWrapper):
            continue
        get_logger().debug("Unwrapping layer '%s'", layer_name)
        m.unwrapper()
        unwrapped.append((layer_name, m.orig_layer))

    for op in ops:
        op.unbind()

    unwrapped_count = 0
    for layer_name, orig_layer in unwrapped:
        with torch.device(device=device):
            fake_quantizer = create_fake_quantizer(orig_layer)
            fake_quantizer, hook_count = apply_hook_ir_to_fake_quantizer(
                orig_layer,
                fake_quantizer,
            )
            if hook_count > 0:
                get_logger().debug(
                    "Applied %d hooks to layer '%s'",
                    hook_count,
                    layer_name,
                )
            model.set_submodule(layer_name, fake_quantizer)
            unwrapped_count += 1

    get_logger().info("Fused and unwrapped %d layers", unwrapped_count)
    return unwrapped_count


__all__ = ["finalize_block"]
