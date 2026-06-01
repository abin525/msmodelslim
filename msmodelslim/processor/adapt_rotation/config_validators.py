"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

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

from msmodelslim.processor.quarot.common.quarot_utils import is_power_of_two
from msmodelslim.utils.exception import SchemaValidateError


def validate_block_size_value(v: int) -> int:
    """校验 block_size：取值范围为-1或大于0且为2的幂的整数"""
    if v == -1:
        return v
    if v <= 0 or not is_power_of_two(v):
        raise SchemaValidateError(f"block_size must be -1 or a positive power of 2, got {v}")
    return v


def validate_max_tp_size_value(v: int) -> int:
    """校验 max_tp_size：必须大于等于1且为2的幂"""
    if v < 1 or not is_power_of_two(v):
        raise SchemaValidateError(f"max_tp_size must be a positive power of 2 or equal to 1, got {v}")
    return v
