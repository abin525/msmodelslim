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

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.timestep.manager import TimestepManager


class TestTimestepManagerSetTimestepIdx(unittest.TestCase):
    """TimestepManager.set_timestep_idx测试类"""

    def setUp(self):
        """每个测试前重置timestep状态"""
        TimestepManager._timestep_var.set(None)

    def test_set_timestep_idx_given_valid_int_when_called_then_stores_value(self):
        """测试设置有效整数索引"""
        TimestepManager.set_timestep_idx(5)
        self.assertEqual(TimestepManager.get_timestep_idx(), 5)

    def test_set_timestep_idx_given_zero_when_called_then_stores_zero(self):
        """测试设置零索引"""
        TimestepManager.set_timestep_idx(0)
        self.assertEqual(TimestepManager.get_timestep_idx(), 0)

    def test_set_timestep_idx_given_negative_int_when_called_then_raises_value_error(self):
        """测试负整数抛出ValueError"""
        with self.assertRaises(ValueError) as cm:
            TimestepManager.set_timestep_idx(-1)
        self.assertIn("non-negative", str(cm.exception))

    def test_set_timestep_idx_given_float_when_called_then_raises_value_error(self):
        """测试浮点数抛出ValueError"""
        with self.assertRaises(ValueError) as cm:
            TimestepManager.set_timestep_idx(1.5)
        self.assertIn("integer", str(cm.exception))

    def test_set_timestep_idx_given_string_when_called_then_raises_value_error(self):
        """测试字符串抛出ValueError"""
        with self.assertRaises(ValueError) as cm:
            TimestepManager.set_timestep_idx("5")
        self.assertIn("integer", str(cm.exception))

    def test_set_timestep_idx_given_consecutive_same_value_when_called_then_logs_warning(self):
        """测试连续设置相同值记录警告"""
        TimestepManager.set_timestep_idx(3)
        TimestepManager.set_timestep_idx(3)
        self.assertEqual(TimestepManager.get_timestep_idx(), 3)

    def test_set_timestep_idx_given_different_values_when_called_then_updates_value(self):
        """测试连续设置不同值更新索引"""
        TimestepManager.set_timestep_idx(1)
        TimestepManager.set_timestep_idx(5)
        self.assertEqual(TimestepManager.get_timestep_idx(), 5)


class TestTimestepManagerGetTimestepIdx(unittest.TestCase):
    """TimestepManager.get_timestep_idx测试类"""

    def setUp(self):
        """每个测试前重置timestep状态"""
        TimestepManager._timestep_var.set(None)

    def test_get_timestep_idx_given_not_set_when_called_then_returns_none(self):
        """测试未设置时返回None"""
        result = TimestepManager.get_timestep_idx()
        self.assertIsNone(result)

    def test_get_timestep_idx_given_set_when_called_then_returns_value(self):
        """测试已设置时返回值"""
        TimestepManager.set_timestep_idx(10)
        result = TimestepManager.get_timestep_idx()
        self.assertEqual(result, 10)

    def test_get_timestep_idx_given_set_to_zero_when_called_then_returns_zero(self):
        """测试设置为0时返回0"""
        TimestepManager.set_timestep_idx(0)
        result = TimestepManager.get_timestep_idx()
        self.assertEqual(result, 0)


if __name__ == '__main__':
    unittest.main()
