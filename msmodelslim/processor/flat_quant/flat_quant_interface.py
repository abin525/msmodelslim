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
from typing import Any, Dict, List, Tuple
from abc import abstractmethod


class FlatQuantInterface:
    @abstractmethod
    def get_flatquant_subgraph(self) -> List[Dict[str, object]]:
        ...

    @abstractmethod
    def forward_layer_batch(
        self,
        request: Any,
        float_output: List[Any],
        index: int,
        batch_size: int,
        device: str,
    ) -> Tuple[Any, Any]:
        ...