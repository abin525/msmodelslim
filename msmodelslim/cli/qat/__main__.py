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
import os
from pathlib import Path

from msmodelslim.app.qat import QATApplication  # pyright: ignore[reportMissingImports]
from msmodelslim.cli.utils import parse_device_string
from msmodelslim.core.context import ContextFactory
from msmodelslim.core.quant_service.proxy import QuantServiceProxy, QuantServiceProxyConfig
from msmodelslim.infra.dataset_loader.vlm_dataset_loader import VLMDatasetLoader
from msmodelslim.infra.file_dataset_loader import FileDatasetLoader
from msmodelslim.utils.security.path import get_valid_read_path


def get_dataset_dir() -> Path:
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    lab_calib_dir = os.path.abspath(os.path.join(cur_dir, "../../lab_calib"))
    lab_calib_dir = get_valid_read_path(lab_calib_dir, is_dir=True)
    return Path(lab_calib_dir)


def main(args) -> None:
    dataset_dir = get_dataset_dir()
    dataset_loader = FileDatasetLoader(dataset_dir)
    vlm_dataset_loader = VLMDatasetLoader(dataset_dir)
    device_type, device_index = parse_device_string(args.device)

    quant_service = QuantServiceProxy(
        QuantServiceProxyConfig(apiversion="proxy"),
        dataset_loader,
        vlm_dataset_loader,
        context_factory=ContextFactory(enable_debug=False),
        debug_info_persistence=None,
    )
    app = QATApplication(quant_service=quant_service)
    app.qat(
        model_type=args.model_type,
        model_path=args.model_path,
        save_path=args.save_path,
        device_type=device_type,
        device_index=device_index,
        config_path=args.config_path,
        trust_remote_code=args.trust_remote_code,
    )

