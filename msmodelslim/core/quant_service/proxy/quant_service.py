#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""
from pathlib import Path
from typing import Optional, Any, List, Dict, Literal

from msmodelslim.core.const import DeviceType
from msmodelslim.utils.logging import logger_setter
from msmodelslim.utils.plugin.plugin_utils import load_plugin_config_class
from msmodelslim.utils.plugin.typed_factory import TypedFactory
from ..base import BaseQuantService
from ..dataset_loader_infra import DatasetLoaderInfra
from ..interface import (
    IQuantService,
    BaseQuantConfig,
    QuantServiceConfig,
    QUANT_SERVICE_PLUGIN_GROUP,
)

# 模块级工厂：供本模块创建所有 quant_service 组件（含 proxy 与各后端），proxy 内部也复用此工厂
_QUANT_SERVICE_FACTORY = TypedFactory[IQuantService](
    entry_point_group=QUANT_SERVICE_PLUGIN_GROUP,
    config_base_class=QuantServiceConfig,
)


class QuantServiceProxyConfig(QuantServiceConfig):
    """proxy 量化服务配置，用于插件选择与 QuantService 初始化。proxy 本身也是一种 quant_service 组件。"""
    apiversion: Literal["proxy"] = "proxy"


@logger_setter(prefix='msmodelslim.core.quant_service.proxy')
class QuantServiceProxy(BaseQuantService):
    """
    量化服务代理：根据 quant_config.apiversion 通过 plugin 机制创建对应 IQuantService 并委托 quantize。
    各 apiversion 对应的 QuantService 为单例，proxy 不重复创建。proxy 本身也作为 quant_service 插件注册。
    """

    def __init__(
            self,
            quant_service_config: QuantServiceProxyConfig,
            dataset_loader: DatasetLoaderInfra,
            vlm_dataset_loader: Optional[DatasetLoaderInfra] = None,
            **kwargs,
    ):
        """QuantServiceConfig 与 dataset_loader、vlm_dataset_loader 分开传入。"""
        self.vlm_dataset_loader = vlm_dataset_loader
        super().__init__(quant_service_config=quant_service_config, dataset_loader=dataset_loader)
        # apiversion -> IQuantService 单例缓存，避免每次 quantize 都创建
        self._service_cache: Dict[str, IQuantService] = {'proxy': self}

    def quantize(
            self,
            quant_config: BaseQuantConfig,
            model_adapter: Any,
            save_path: Optional[Path] = None,
            device: DeviceType = DeviceType.NPU,
            device_indices: Optional[List[int]] = None,
    ) -> None:
        apiversion = quant_config.apiversion
        dataset_loader = self._dataset_loader_for_apiversion(apiversion)
        if apiversion not in self._service_cache:
            backend_config_class = load_plugin_config_class(QUANT_SERVICE_PLUGIN_GROUP, apiversion)
            backend_config = backend_config_class(apiversion=apiversion)
            self._service_cache[apiversion] = _QUANT_SERVICE_FACTORY.create(
                backend_config, dataset_loader=dataset_loader
            )
        quant_service = self._service_cache[apiversion]
        quant_service.quantize(
            quant_config=quant_config,
            model_adapter=model_adapter,
            save_path=save_path,
            device=device,
            device_indices=device_indices,
        )

    def _dataset_loader_for_apiversion(self, apiversion: str) -> DatasetLoaderInfra:
        """
        按 apiversion 选择数据集加载器。
        需要 VLM 专用加载器的服务使用 vlm_dataset_loader，其余使用默认 dataset_loader。
        """
        if apiversion == 'multimodal_vlm_modelslim_v1':
            return self.vlm_dataset_loader
        return self.dataset_loader
