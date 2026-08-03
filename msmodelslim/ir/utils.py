"""
Copyright (c) Microsoft Corporation.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.
Licensed under the MIT License.

Name:    mx_ops.py

Pytorch methods for MX quantization.

Usage Notes:
 - Use the "Exposed Methods" below to implement autograd functions
 - Use autograd functions to then implement torch.nn.Module(s)
 - Do *not* use methods in this file in Modules, they have no defined
   backwards pass and will block gradient computation.
 - Avoid importing internal function if at all possible.

Exposed Methods:
    quantize_mx_op - quantizes a tensor to MX format.

Internal Methods:
    _safe_lshift, _safe_rshift - fp16 compatible shifts
    _shared_exponents - Returns MX shared exponent for the passed tensor
    _reshape_to_blocks - tiles a tensor by splitting one dim into two
    _undo_reshape_to_blocks - undos the above reshaping
    _quantize_mx - quantizes a tensor to MX format
"""

import torch
from typing import Optional

from msmodelslim.utils.exception import SchemaValidateError


def validate_mx_dynamic_weight_scale(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    block_size: Optional[int] = None,
    require_block_numel: bool = False,
) -> None:
    """Validate MX dynamic Linear weight / scale (/ optional bias) shapes.

    - Always: ``weight`` is 2D ``[out, in]``; ``weight_scale`` ndim in ``(2, 3)``
      and ``shape[0] == out``.
    - Optional bias: 1D with ``shape[0] == out``.
    - When ``require_block_numel``: ``weight_scale.numel() == out * (in // block_size)``
      (strict per-block layout, used by W4A4 MX path).
    """
    if weight.ndim != 2:
        raise SchemaValidateError(f"weight must be 2D [out, in], got {tuple(weight.shape)}")
    out_features, in_features = weight.shape[0], weight.shape[1]

    if bias is not None:
        if bias.ndim != 1:
            raise SchemaValidateError(f"bias must be 1D, got {tuple(bias.shape)}")
        if bias.shape[0] != out_features:
            raise SchemaValidateError(
                f"bias dim 0 ({bias.shape[0]}) != weight dim 0 ({out_features})"
            )

    if weight_scale.ndim not in (2, 3):
        raise SchemaValidateError(
            f"weight_scale must be 2D or 3D, got ndim={weight_scale.ndim} "
            f"shape={tuple(weight_scale.shape)}"
        )
    if weight_scale.shape[0] != out_features:
        raise SchemaValidateError(
            f"weight_scale dim 0 ({weight_scale.shape[0]}) != weight dim 0 ({out_features})"
        )

    if require_block_numel:
        if block_size is None or block_size <= 0:
            raise SchemaValidateError(
                f"block_size must be > 0 when require_block_numel=True, got {block_size}"
            )
        n_blocks = in_features // block_size
        expected_numel = out_features * n_blocks
        if weight_scale.numel() != expected_numel:
            raise SchemaValidateError(
                f"weight_scale has {weight_scale.numel()} elements, "
                f"expected {out_features} x {n_blocks} = {expected_numel} "
                f"(weight shape {tuple(weight.shape)}, block_size {block_size})"
            )


def reshape_to_blocks(a, axes, block_size):
    if axes is None:
        raise SchemaValidateError(
            "axes required in order to determine which "
            "dimension toapply block size to"
        )
    if block_size <= 0:
        raise SchemaValidateError("block_size <= 0 in _reshape_to_blocks")
    # Fix axes to be positive and sort them
    axes = [(x + len(a.shape) if x < 0 else x) for x in axes]
    if not all(x >= 0 for x in axes):
        raise SchemaValidateError("All elements must be greater than or equal to 0")
    axes = sorted(axes)

    # Add extra dimension for tiles
    for i, axis in enumerate(axes):
        new_axis = axis + i  # Shift axes due to added dimensions
        a = torch.unsqueeze(a, dim=new_axis + 1)

    # Pad to block_size
    orig_shape = a.size()
    pad = [0, 0] * len(orig_shape)

    do_padding = False
    for axis in axes:
        pre_pad_size = orig_shape[axis]
        # Don't pad if the axis is short enough to fit inside one tile
        if pre_pad_size % block_size == 0:
            pad[2 * axis] = 0
        else:
            pad[2 * axis] = block_size - pre_pad_size % block_size
            do_padding = True

    if do_padding:
        pad = list(reversed(pad))
        a = torch.nn.functional.pad(a, pad, mode="constant")

    def _reshape(shape, reshape_block_size):
        for axis in axes:
            # Reshape to tiles if axis length > reshape_block_size
            if shape[axis] >= reshape_block_size:
                if not (shape[axis] % reshape_block_size == 0):
                    raise SchemaValidateError(
                        f"Dim {axis} size ({shape[axis]} not divisible by block size ({reshape_block_size})."
                    )
                shape[axis + 1] = reshape_block_size
                shape[axis] = shape[axis] // reshape_block_size
            # Otherwise preserve length and insert a 1 into the shape
            else:
                shape[axis + 1] = shape[axis]
                shape[axis] = 1
        return shape

    # Reshape to tiles
    padded_shape = a.size()
    reshape = _reshape(list(padded_shape), block_size)

    a = a.view(reshape)
    return a, axes, orig_shape, padded_shape


def undo_reshape_to_blocks(a, padded_shape, orig_shape, axes):
    # Undo tile reshaping
    a = a.view(padded_shape)
    # Undo padding
    if not list(padded_shape) == list(orig_shape):
        slices = [slice(0, x) for x in orig_shape]
        a = a[slices]
    for axis in reversed(axes):
        # Remove extra dimension
        a = torch.squeeze(a, dim=axis + 1)
    return a
