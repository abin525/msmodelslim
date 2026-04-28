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
        if result.passed:
            get_logger().info("PASSED")
            return

        errors = result.errors
        get_logger().error("FAILED, %d error%s", len(errors), "s" if len(errors) > 1 else "")

        type_width = max(4, max((len(e.error_type) for e in errors), default=0))
        loc_width = max(3, max((len(e.location) for e in errors), default=0))
        msg_width = max(3, max((len(e.message) for e in errors), default=0))
        sug_width = max(7, max((len(e.suggestion) for e in errors), default=0))

        get_logger().error(
            f"{'type':<{type_width}}  {'loc':<{loc_width}}  "
            f"{'msg':<{msg_width}}  {'suggest':<{sug_width}}"
        )
        for err in errors:
            get_logger().error(
                f"{err.error_type:<{type_width}}  {err.location:<{loc_width}}  "
                f"{err.message:<{msg_width}}  {err.suggestion:<{sug_width}}"
            )
