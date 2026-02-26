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

__all__ = [
    'AdaptRotationStage1Processor',
    'AdaptRotationStage1ProcessorConfig',
    'AdaptRotationStage2Processor',
    'AdaptRotationStage2ProcessorConfig',
]

from .adapt_rotation_stage1 import AdaptRotationStage1Processor, AdaptRotationStage1ProcessorConfig
from .adapt_rotation_stage2 import AdaptRotationStage2Processor, AdaptRotationStage2ProcessorConfig

