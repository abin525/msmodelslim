#!/usr/bin/env python
# -*- coding: UTF-8 -*-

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
from msmodelslim.app.config_check.result_displayer_infra import ConfigCheckResultDisplayerInfra, ConfigCheckResult
from msmodelslim.utils.logging import get_logger


class LoggingConfigCheckResultDisplayer(ConfigCheckResultDisplayerInfra):
    def display_result(self, result: ConfigCheckResult) -> None:
        """打印配置校验结果"""
        get_logger().info("=" * 80)
        get_logger().info("Config Validation Result")
        get_logger().info("=" * 80)
        get_logger().info("Config path: %s", result.config_path)
        
        if result.passed:
            get_logger().info("Status: PASSED")
        else:
            get_logger().error("Status: FAILED")
            get_logger().error("-" * 80)
            for msg in result.error_messages:
                get_logger().error("  %s", msg)
        
        get_logger().info("=" * 80)