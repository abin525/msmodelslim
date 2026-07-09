#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Unified block forward capture for trainable linear quant."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import List, Optional

import torch

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.utils.logging import get_logger

from .data import BlockOutput, TLQBlockDataHandler


def _output_to_cpu(output: BlockOutput) -> BlockOutput:
    if isinstance(output, (tuple, list)):
        return type(output)(o.cpu() if isinstance(o, torch.Tensor) else o for o in output)
    if isinstance(output, torch.Tensor):
        return output.cpu()
    return output


@dataclass(frozen=True)
class ForwardCapturePolicy:
    """Controls how block forward outputs are captured."""

    to_cpu: bool = False
    gc_per_sample: bool = False
    log_device_memory: bool = False

    @classmethod
    def preprocess_default(cls) -> ForwardCapturePolicy:
        return cls(to_cpu=True, gc_per_sample=True, log_device_memory=True)

    @classmethod
    def quanted_input_default(cls) -> ForwardCapturePolicy:
        return cls(to_cpu=False, gc_per_sample=False, log_device_memory=False)


class BlockForwardCapture:
    """Run block forward and collect outputs under a consistent policy."""

    def __init__(
        self,
        handler: TLQBlockDataHandler,
        default_policy: Optional[ForwardCapturePolicy] = None,
    ) -> None:
        self._handler = handler
        self._default_policy = default_policy or ForwardCapturePolicy.preprocess_default()

    @staticmethod
    def _log_npu_mem(tag: str) -> None:
        if hasattr(torch, "npu"):
            allocated = torch.npu.memory_allocated() / 1024**3
            reserved = torch.npu.memory_reserved() / 1024**3
            get_logger().info(
                "[MEM %s] allocated=%.2fGB, reserved=%.2fGB",
                tag,
                allocated,
                reserved,
            )

    def capture(
        self,
        request: BatchProcessRequest,
        *,
        policy: Optional[ForwardCapturePolicy] = None,
    ) -> List[BlockOutput]:
        active = policy or self._default_policy
        if active.log_device_memory:
            self._log_npu_mem("BEFORE_FORWARD")

        outputs: List[BlockOutput] = []
        for data in request.datas:
            args, kwargs = data
            if not args and not kwargs:
                continue
            output = request.module(*args, **kwargs)
            if active.to_cpu:
                output = _output_to_cpu(output)
            outputs.append(output)
            if active.gc_per_sample:
                gc.collect()
                if hasattr(torch, "npu"):
                    torch.npu.empty_cache()

        if active.log_device_memory:
            self._log_npu_mem("AFTER_FORWARD")

        return self._handler.format_capture_outputs(outputs)

    def capture_to_request(
        self,
        request: BatchProcessRequest,
        *,
        policy: Optional[ForwardCapturePolicy] = None,
    ) -> List[BlockOutput]:
        outputs = self.capture(request, policy=policy)
        request.outputs = outputs
        return outputs

    def capture_and_cleanup(
        self,
        request: BatchProcessRequest,
        *,
        policy: Optional[ForwardCapturePolicy] = None,
    ) -> List[BlockOutput]:
        """Capture outputs, clear ``request.outputs``, optionally run post-capture gc."""
        active = policy or self._default_policy
        outputs = self.capture(request, policy=active)
        request.outputs = None
        if active.gc_per_sample:
            gc.collect()
            if hasattr(torch, "npu"):
                torch.npu.empty_cache()
        if active.log_device_memory:
            self._log_npu_mem("AFTER_CLEANUP")
        return outputs


__all__ = ["BlockForwardCapture", "ForwardCapturePolicy"]
