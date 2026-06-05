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


class TestTimestepManagerIntegration(unittest.TestCase):
    """TimestepManager集成测试类"""

    def setUp(self):
        """每个测试前重置timestep状态"""
        TimestepManager._timestep_var.set(None)

    def test_set_then_get_when_called_sequentially_then_returns_correct_values(self):
        """测试连续设置和获取"""
        for i in range(5):
            TimestepManager.set_timestep_idx(i)
            self.assertEqual(TimestepManager.get_timestep_idx(), i)

    def test_set_timestep_idx_given_large_value_when_called_then_stores_value(self):
        """测试大数值索引"""
        TimestepManager.set_timestep_idx(10000)
        self.assertEqual(TimestepManager.get_timestep_idx(), 10000)

    def test_get_timestep_idx_given_multiple_contexts_when_called_then_isolation(self):
        """测试上下文隔离"""
        TimestepManager.set_timestep_idx(42)
        self.assertEqual(TimestepManager.get_timestep_idx(), 42)
        # 重置后应返回None
        TimestepManager._timestep_var.set(None)
        self.assertIsNone(TimestepManager.get_timestep_idx())


if __name__ == '__main__':
    unittest.main()
