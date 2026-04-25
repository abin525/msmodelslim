#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
量化保存格式默认基类 :class:`QuantFormat`，与 ``modelslim_v1/quant_service.py`` 中
:class:`~msmodelslim.core.quant_service.modelslim_v1.quant_service.ModelslimV1QuantService`
继承 :class:`~msmodelslim.core.quant_service.interface.IQuantService` 的关系一致：

具体导出类（如 :class:`~msmodelslim.format.ascendv1_format.ascendv1.AscendV1Saver`）继承
:class:`QuantFormat`，仅实现各 ``on_xxx`` 与 :meth:`finalize_export_outputs`。
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, Callable, Dict, Set, Type
from torch import nn

import msmodelslim.ir as qir
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.utils.logging import get_logger

from msmodelslim.format.interface import IFormat


class QuantFormat(IFormat):
    """QIR 遍历与类型分发的默认实现；子类实现落盘语义。"""

    format_name: str = "unknown"
    version: str = "1.0.0"

    model: nn.Module
    config: Any
    adapter: object
    processed_modules: Set[nn.Module]
    _qir_process_map: Dict[Type[nn.Module], Callable[[str, nn.Module], None]]

    def __init__(self, model: nn.Module, config: Any, adapter: object, **kwargs: Any) -> None:
        del kwargs
        self.model = model
        self.config = config
        self.adapter = adapter
        self.processed_modules = set()
        self._qir_process_map = self._build_qir_process_map()
        print("===========================================================QuantFormat init===========================================================")

    def _build_qir_process_map(self) -> Dict[Type[nn.Module], Callable[[str, nn.Module], None]]:
        print("===========================================================build_qir_process_map===========================================================")
        return {
            qir.W8A8StaticFakeQuantLinear: self.on_w8a8_static,
            qir.W8A16StaticPerChannelFakeQuantLinear: self.on_w8a16_static_per_channel,
            qir.W8A16StaticPerGroupFakeQuantLinear: self.on_w8a16_static_per_group,
            qir.W8A8DynamicPerChannelFakeQuantLinear: self.on_w8a8_dynamic_per_channel,
            qir.W8A8PDMixFakeQuantLinear: self.on_w8a8_pd_mix,
            qir.W8A8DynamicPerGroupFakeQuantLinear: self.on_w8a8_dynamic_per_group,
            qir.W4A4DynamicPerChannelFakeQuantLinear: self.on_w4a4_dynamic_per_channel,
            qir.W4A4DynamicPerGroupFakeQuantLinear: self.on_w4a4_dynamic_per_group,
            qir.W8A8MXDynamicPerBlockFakeQuantLinear: self.on_w8a8_mx_dynamic_per_block,
            qir.W4A8MXDynamicPerBlockFakeQuantLinear: self.on_w4a8_mx_dynamic_per_block,
            qir.W4A4MXDynamicPerBlockFakeQuantLinear: self.on_w4a4_mx_dynamic_per_block,
            qir.W4A8DynamicFakeQuantLinear: self.on_w4a8_dynamic,
            nn.Linear: self.on_float_linear,
            nn.Module: self.on_float_module,
            qir.FakeQuantDynamicCache: self.on_dynamic_cache,
            qir.FakeQuantActivationPerHead: self.on_activation_per_head,
            qir.FakeQuantActivationPerToken: self.on_activation_per_token,
            qir.W16A16sLinear: self.on_w16a16s,
            qir.QuarotOnlineHeadRotationWrapper: self.on_rotation_wrapper,
            qir.QuarotOnlineKroneckerRotationWrapper: self.on_kronecker_rotation_wrapper,
            qir.QuaRotExtraInfoWrapperIR: self.on_quarot_extra_info_wrapper,
            qir.OnlineRotationWrapper: self.on_online_rotation_wrapper,
            qir.WFP8AFP8DynamicPerChannelFakeQuantLinear: self.on_wfp8afp8_dynamic_per_channel,
            qir.FlatQuantOnlineWrapper: self.on_flat_clip_wrapper,
            qir.NonFusionSmoothQuantWrapper: self.on_non_fusion_smooth_quant_wrapper,
        }

    def dispatch(self, prefix: str, module: nn.Module) -> None:
        get_logger().debug("Processing module %r for %r", type(module).__name__, prefix)
        print("===========================================================dispatch===========================================================", type(module).__name__, prefix)
        handler = self._qir_process_map.get(type(module))
        if handler is not None:
            handler(prefix, module)
        else:
            self.on_float_module(prefix, module)
        self.processed_modules.add(module)

    def dispatch_maybe_wrapper_ir(self, prefix: str, module: nn.Module) -> None:
        print("===========================================================dispatch_maybe_wrapper_ir===========================================================", type(module).__name__, prefix)
        if isinstance(module, qir.WrapperIR):
            wrapped_module = module.wrapped_module
            if not module.is_atomic():
                self.dispatch(prefix, wrapped_module)
            self.dispatch(prefix, module)
        else:
            self.dispatch(prefix, module)

    def support_distributed(self) -> bool:
        return False

    def need_kv_cache(self):
        return False

    def preprocess(self, request: BatchProcessRequest) -> None:
        #del request
        print("=======================================================QuantFormat.preprocess===========================================================")
        pass

    def postprocess(self, request: BatchProcessRequest) -> None:
        #del request
        print("=======================================================QuantFormat.postprocess===========================================================")
        pass

    def post_run(self, model: nn.Module) -> None:
        print("=======================================================QuantFormat.post_run===========================================================")
        pass

    def on_w8a8_static(self, prefix: str, module: qir.W8A8StaticFakeQuantLinear):
        raise NotImplementedError(f"Implement on_w8a8_static for {self.__class__.__name__}")

    def on_w8a16_static_per_channel(self, prefix: str, module: qir.W8A16StaticPerChannelFakeQuantLinear):
        raise NotImplementedError(f"Implement on_w8a16_static_per_channel for {self.__class__.__name__}")

    def on_w8a16_static_per_group(self, prefix: str, module: qir.W8A16StaticPerGroupFakeQuantLinear):
        raise NotImplementedError(f"Implement on_w8a16_static_per_group for {self.__class__.__name__}")

    def on_w8a8_dynamic_per_channel(self, prefix: str, module: qir.W8A8DynamicPerChannelFakeQuantLinear):
        print("===========================================================on_w8a8_dynamic_per_channel===========================================================", prefix, module)
        raise NotImplementedError(f"Implement on_w8a8_dynamic_per_channel for {self.__class__.__name__}")

    def on_w8a8_pd_mix(self, prefix: str, module: qir.W8A8PDMixFakeQuantLinear):
        raise NotImplementedError(f"Implement on_w8a8_pd_mix for {self.__class__.__name__}")

    def on_w8a8_dynamic_per_group(self, prefix: str, module: qir.W8A8DynamicPerGroupFakeQuantLinear):
        raise NotImplementedError(f"Implement on_w8a8_dynamic_per_group for {self.__class__.__name__}")

    def on_wfp8afp8_dynamic_per_channel(self, prefix: str, module: qir.WFP8AFP8DynamicPerChannelFakeQuantLinear):
        raise NotImplementedError(f"Implement on_wfp8afp8_dynamic_per_channel for {self.__class__.__name__}")

    def on_w4a4_dynamic_per_channel(self, prefix: str, module: qir.W4A4DynamicPerChannelFakeQuantLinear):
        raise NotImplementedError(f"Implement on_w4a4_dynamic_per_channel for {self.__class__.__name__}")

    def on_w4a4_dynamic_per_group(self, prefix: str, module: qir.W4A4DynamicPerGroupFakeQuantLinear):
        raise NotImplementedError(f"Implement on_w4a4_dynamic_per_group for {self.__class__.__name__}")

    def on_w4a4_mx_dynamic_per_block(self, prefix: str, module: qir.W4A4MXDynamicPerBlockFakeQuantLinear):
        raise NotImplementedError(f"Implement on_w4a4_mx_dynamic_per_block for {self.__class__.__name__}")

    def on_w8a8_mx_dynamic_per_block(self, prefix: str, module: qir.W8A8MXDynamicPerBlockFakeQuantLinear):
        raise NotImplementedError(f"Implement on_w8a8_mx_dynamic_per_block for {self.__class__.__name__}")

    def on_w4a8_mx_dynamic_per_block(self, prefix: str, module: qir.W4A8MXDynamicPerBlockFakeQuantLinear):
        raise NotImplementedError(f"Implement on_w4a8_mx_dynamic_per_block for {self.__class__.__name__}")

    def on_w4a8_dynamic(self, prefix: str, module: qir.W4A8DynamicFakeQuantLinear):
        raise NotImplementedError(f"Implement on_w4a8_dynamic for {self.__class__.__name__}")

    def on_float_linear(self, prefix: str, module: nn.Linear):
        raise NotImplementedError(f"Implement on_float_linear for {self.__class__.__name__}")

    def on_float_module(self, prefix: str, module: nn.Module):
        raise NotImplementedError(f"Implement on_float_module for {self.__class__.__name__}")

    def on_dynamic_cache(self, prefix: str, module: qir.FakeQuantDynamicCache):
        raise NotImplementedError(f"Implement on_dynamic_cache for {self.__class__.__name__}")

    def on_activation_per_head(self, prefix: str, module: qir.FakeQuantActivationPerHead):
        raise NotImplementedError(f"Implement on_activation_per_head for {self.__class__.__name__}")

    def on_activation_per_token(self, prefix: str, module: qir.FakeQuantActivationPerToken):
        raise NotImplementedError(f"Implement on_activation_per_token for {self.__class__.__name__}")

    def on_rotation_wrapper(self, prefix: str, module: qir.QuarotOnlineHeadRotationWrapper):
        self.dispatch(prefix, module.wrapped_module)

    def on_kronecker_rotation_wrapper(self, prefix: str, module: qir.QuarotOnlineKroneckerRotationWrapper):
        self.dispatch(prefix, module.wrapped_module)

    def on_quarot_extra_info_wrapper(self, prefix: str, module: qir.QuaRotExtraInfoWrapperIR):
        raise NotImplementedError(f"Implement on_quarot_extra_info_wrapper for {self.__class__.__name__}")

    def on_flat_clip_wrapper(self, prefix: str, module: qir.FlatQuantOnlineWrapper):
        self.dispatch(prefix, module.wrapped_module)

    def on_non_fusion_smooth_quant_wrapper(self, prefix: str, module: qir.NonFusionSmoothQuantWrapper):
        raise NotImplementedError(f"Implement on_non_fusion_smooth_quant_wrapper for {self.__class__.__name__}")

    def on_w16a16s(self, prefix: str, module: qir.W16A16sLinear):
        raise NotImplementedError(f"Implement on_w16a16s for {self.__class__.__name__}")

    def on_online_rotation_wrapper(self, prefix: str, module: qir.OnlineRotationWrapper):
        raise NotImplementedError(f"Implement on_online_rotation_wrapper for {self.__class__.__name__}")


__all__ = ["QuantFormat"]
