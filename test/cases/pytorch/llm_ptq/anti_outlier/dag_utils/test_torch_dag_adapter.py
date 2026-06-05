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

from msmodelslim.pytorch.llm_ptq.anti_outlier.dag_utils.torch_dag_adapter import DagNodeInfo


class TestDagNodeInfoInit(unittest.TestCase):
    """DagNodeInfo初始化测试类"""

    def test_init_given_valid_params_when_constructed_then_stores_attributes(self):
        """测试有效参数构造"""
        info = DagNodeInfo(
            name="test_node",
            class_type="Linear",
            input_nodes=["input1"],
            output_nodes=["output1"],
        )
        self.assertEqual(info.name, "test_node")
        self.assertEqual(info.class_type, "Linear")
        self.assertEqual(info.input_nodes, ["input1"])
        self.assertEqual(info.output_nodes, ["output1"])

    def test_init_given_empty_lists_when_constructed_then_stores_empty(self):
        """测试空列表构造"""
        info = DagNodeInfo(
            name="node",
            class_type="Norm",
            input_nodes=[],
            output_nodes=[],
        )
        self.assertEqual(info.input_nodes, [])
        self.assertEqual(info.output_nodes, [])


class TestDagNodeInfoEq(unittest.TestCase):
    """DagNodeInfo.__eq__方法测试类"""

    def test_eq_given_same_attributes_when_compared_then_returns_true(self):
        """测试相同属性返回True"""
        info1 = DagNodeInfo("node", "Linear", ["in1"], ["out1"])
        info2 = DagNodeInfo("node", "Linear", ["in1"], ["out1"])
        self.assertEqual(info1, info2)

    def test_eq_given_different_name_when_compared_then_returns_false(self):
        """测试不同名称返回False"""
        info1 = DagNodeInfo("node1", "Linear", ["in1"], ["out1"])
        info2 = DagNodeInfo("node2", "Linear", ["in1"], ["out1"])
        self.assertNotEqual(info1, info2)

    def test_eq_given_different_class_type_when_compared_then_returns_false(self):
        """测试不同类型返回False"""
        info1 = DagNodeInfo("node", "Linear", ["in1"], ["out1"])
        info2 = DagNodeInfo("node", "Conv2d", ["in1"], ["out1"])
        self.assertNotEqual(info1, info2)

    def test_eq_given_different_input_nodes_when_compared_then_returns_false(self):
        """测试不同输入节点返回False"""
        info1 = DagNodeInfo("node", "Linear", ["in1"], ["out1"])
        info2 = DagNodeInfo("node", "Linear", ["in2"], ["out1"])
        self.assertNotEqual(info1, info2)

    def test_eq_given_different_output_nodes_when_compared_then_returns_false(self):
        """测试不同输出节点返回False"""
        info1 = DagNodeInfo("node", "Linear", ["in1"], ["out1"])
        info2 = DagNodeInfo("node", "Linear", ["in1"], ["out2"])
        self.assertNotEqual(info1, info2)


if __name__ == '__main__':
    unittest.main()
