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

import torch
from torch import nn

from msmodelslim.utils.logging import logger_setter
from . import Qwen3VLMoeModelAdapter


@logger_setter()
class Qwen3VLMoeModelAdapterFP16(Qwen3VLMoeModelAdapter):
    """FP16适配器：仅重写模型创建方法，其余逻辑复用父类"""

    def _create_model_instance(self, model_cls) -> nn.Module:
        return model_cls.from_pretrained(
            self.model_path,
            config=self.config,
            trust_remote_code=self.trust_remote_code,
            torch_dtype=torch.float16,
            local_files_only=True,
            device_map="cpu",
            attn_implementation='eager'
        ).eval()
