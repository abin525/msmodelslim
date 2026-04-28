#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/Mulan PSL v2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

import sys
from msmodelslim.app.config_check.application import ConfigCheckApplication


def main(args):
    """
    Main function for config check command

    Args:
        args: Command line arguments
    """
    app = ConfigCheckApplication()

    if args.practice and args.config_path:
        passed, message = app.check_quant_config(args.config_path)

        if passed:
            sys.exit(0)
        else:
            sys.exit(1)
    else:
        print("Error: Please specify --practice and --config_path options")
        print("Usage: msmodelslim check --practice --config_path <config_path>")
        sys.exit(1)
