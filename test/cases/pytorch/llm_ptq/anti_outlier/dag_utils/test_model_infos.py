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

import unittest

from msmodelslim.pytorch.llm_ptq.anti_outlier.dag_utils.model_infos import ModuleType


class TestModuleType(unittest.TestCase):
    """ModuleType枚举测试类"""

    def test_enum_values_when_accessed_then_returns_correct_strings(self):
        """测试枚举值与字符串对应关系"""
        self.assertEqual(ModuleType.CONV2D.value, "Conv2d")
        self.assertEqual(ModuleType.ADD.value, "__add__")
        self.assertEqual(ModuleType.IADD.value, "__iadd__")
        self.assertEqual(ModuleType.LINEAR.value, "Linear")
        self.assertEqual(ModuleType.BATCHNORM.value, "BatchNorm2d")
        self.assertEqual(ModuleType.CONCAT.value, "cat")
        self.assertEqual(ModuleType.RELU.value, "ReLU")
        self.assertEqual(ModuleType.GETITEM.value, "__getitem__")
        self.assertEqual(ModuleType.LAYERNORM.value, "Layernorm")

    def test_enum_count_when_accessed_then_returns_nine(self):
        """测试枚举成员数量为9"""
        self.assertEqual(len(ModuleType), 9)

    def test_enum_is_str_subclass_when_checked_then_returns_true(self):
        """测试ModuleType是str的子类"""
        self.assertTrue(issubclass(ModuleType, str))

    def test_enum_member_when_compared_with_string_then_equal(self):
        """测试枚举成员与字符串比较相等"""
        self.assertEqual(ModuleType.LINEAR, "Linear")
        self.assertEqual(ModuleType.CONV2D, "Conv2d")


if __name__ == '__main__':
    unittest.main()
