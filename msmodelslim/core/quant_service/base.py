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
from typing import Optional

from msmodelslim.core.quant_service.dataset_loader_infra import DatasetLoaderInfra
from .interface import IQuantService, QuantServiceConfig


class BaseQuantService(IQuantService):
    """量化服务基类：QuantServiceConfig 与 dataset_loader 分开传入，quantize 由 IQuantService 约定。"""
    backend_name: str = "Unknown"

    def __init__(
        self,
        quant_service_config: Optional[QuantServiceConfig] = None,
        dataset_loader: Optional[DatasetLoaderInfra] = None,
        **kwargs,
    ):
        self.quant_service_config = quant_service_config
        self.dataset_loader = dataset_loader
