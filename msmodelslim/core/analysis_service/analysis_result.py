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
from typing import List, Dict, Any


class AnalysisResult:
    """Analysis result containing layer scores and metadata"""

    def __init__(self, layer_scores: List[Dict[str, Any]], method: str, patterns: List[str]):
        self.layer_scores = layer_scores  # List of {'name': str, 'score': float}
        self.method = method
        self.patterns = patterns

    def get_sorted_layers(self, reverse: bool = True) -> List[Dict[str, Any]]:
        """Get layers sorted by score"""
        return sorted(self.layer_scores, key=lambda x: x['score'], reverse=reverse)
