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
from unittest.mock import MagicMock

from msmodelslim.pytorch.llm_ptq.anti_outlier.dag_utils.model_structure_process import StructureProcess
from msmodelslim.pytorch.llm_ptq.anti_outlier.dag_utils.model_infos import ModuleType


def _make_dag_node_mock(name, in_features, out_features, op_type=ModuleType.LINEAR, inputs=None):
    """创建DagNode mock对象"""
    node = MagicMock()
    node.name_in_network = name
    node.node.in_features = in_features
    node.node.out_features = out_features
    node.op_type = op_type
    node.inputs = inputs if inputs is not None else [MagicMock()]
    node.input_nodes = [MagicMock()]
    return node


class TestStructureProcessIsFfnMatmul(unittest.TestCase):
    """StructureProcess.is_ffn_matmul静态方法测试类"""

    def test_is_ffn_matmul_given_non_matching_length_when_called_then_returns_false(self):
        """测试长度不匹配返回False"""
        matmul_list = (MagicMock(), MagicMock())
        result = StructureProcess.is_ffn_matmul(matmul_list, ffn_matmul_num=3)
        self.assertFalse(result)

    def test_is_ffn_matmul_given_empty_tuple_when_called_then_returns_false(self):
        """测试空元组返回False"""
        result = StructureProcess.is_ffn_matmul((), ffn_matmul_num=2)
        self.assertFalse(result)

    def test_is_ffn_matmul_given_matching_length_2_when_called_then_checks_features(self):
        """测试长度为2时检查features"""
        mock_prev = MagicMock()
        mock_prev.node.in_features = 64
        mock_prev.node.out_features = 128
        mock_after = MagicMock()
        mock_after.node.in_features = 128
        mock_after.node.out_features = 64
        matmul_list = (mock_prev, mock_after)
        result = StructureProcess.is_ffn_matmul(matmul_list, ffn_matmul_num=2)
        self.assertTrue(result)

    def test_is_ffn_matmul_given_mismatched_features_2_when_called_then_returns_false(self):
        """测试长度为2但features不匹配返回False"""
        mock_prev = MagicMock()
        mock_prev.node.in_features = 64
        mock_prev.node.out_features = 128
        mock_after = MagicMock()
        mock_after.node.in_features = 256
        mock_after.node.out_features = 64
        matmul_list = (mock_prev, mock_after)
        result = StructureProcess.is_ffn_matmul(matmul_list, ffn_matmul_num=2)
        self.assertFalse(result)

    def test_is_ffn_matmul_given_matching_length_3_when_called_then_checks_llama_pattern(self):
        """测试长度为3时检查LLAMA模式"""
        mock_mat0 = MagicMock()
        mock_mat0.node.in_features = 128
        mock_mat0.node.out_features = 256
        mock_mat1 = MagicMock()
        mock_mat1.node.in_features = 256
        mock_mat1.node.out_features = 128
        mock_mat2 = MagicMock()
        mock_mat2.node.in_features = 128
        mock_mat2.node.out_features = 128
        matmul_list = (mock_mat0, mock_mat1, mock_mat2)
        result = StructureProcess.is_ffn_matmul(matmul_list, ffn_matmul_num=3)
        self.assertTrue(result)

    def test_is_ffn_matmul_given_mismatched_length_3_when_called_then_returns_false(self):
        """测试长度为3但features不匹配返回False"""
        mock_mat0 = MagicMock()
        mock_mat0.node.in_features = 128
        mock_mat0.node.out_features = 256
        mock_mat1 = MagicMock()
        mock_mat1.node.in_features = 999
        mock_mat1.node.out_features = 128
        mock_mat2 = MagicMock()
        mock_mat2.node.in_features = 128
        mock_mat2.node.out_features = 999
        matmul_list = (mock_mat0, mock_mat1, mock_mat2)
        result = StructureProcess.is_ffn_matmul(matmul_list, ffn_matmul_num=3)
        self.assertFalse(result)

    def test_is_ffn_matmul_given_unsupported_ffn_num_when_called_then_raises_exception(self):
        """测试不支持的ffn_matmul_num抛出异常"""
        matmul_list = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
        with self.assertRaises(Exception) as cm:
            StructureProcess.is_ffn_matmul(matmul_list, ffn_matmul_num=4)
        self.assertIn("unsupported", str(cm.exception))


class TestStructureProcessMhsaMatmulProcess(unittest.TestCase):
    """StructureProcess.mhsa_matmul_process静态方法测试类"""

    def test_mhsa_matmul_process_given_wrong_length_when_called_then_returns_early(self):
        """测试长度不等于2时直接返回"""
        qkv_list = []
        proj_list = []
        StructureProcess.mhsa_matmul_process((MagicMock(),), qkv_list, proj_list)
        self.assertEqual(len(qkv_list), 0)
        self.assertEqual(len(proj_list), 0)

    def test_mhsa_matmul_process_given_fused_qkv_when_called_then_appends_single(self):
        """测试融合QKV（out_features*3 == qkv_out_features）"""
        proj_mat = MagicMock()
        proj_mat.node.out_features = 64
        proj_mat.name_in_network = "proj"
        qkv_mat = MagicMock()
        qkv_mat.node.out_features = 192  # 64 * 3
        qkv_mat.name_in_network = "qkv"
        qkv_list = []
        proj_list = []
        StructureProcess.mhsa_matmul_process((proj_mat, qkv_mat), qkv_list, proj_list)
        self.assertEqual(len(qkv_list), 1)
        self.assertEqual(qkv_list[0], ["qkv"])
        self.assertEqual(proj_list[0], "proj")

    def test_mhsa_matmul_process_given_separate_qkv_when_called_then_appends_three(self):
        """测试分离QKV（out_features相等，有3个子节点）"""
        proj_mat = MagicMock()
        proj_mat.node.out_features = 64
        proj_mat.name_in_network = "proj"
        qkv_mat = MagicMock()
        qkv_mat.node.out_features = 64
        qkv_mat.name_in_network = "qkv_fused"
        qkv_mat.inputs = [MagicMock()]
        # 创建3个LINEAR子节点
        q_item0 = MagicMock()
        q_item0.op_type = ModuleType.LINEAR
        q_item0.name_in_network = "q_proj"
        q_item1 = MagicMock()
        q_item1.op_type = ModuleType.LINEAR
        q_item1.name_in_network = "k_proj"
        q_item2 = MagicMock()
        q_item2.op_type = ModuleType.LINEAR
        q_item2.name_in_network = "v_proj"
        input_node = MagicMock()
        input_node.output_nodes = [q_item0, q_item1, q_item2]
        qkv_mat.input_nodes = [input_node]
        qkv_list = []
        proj_list = []
        StructureProcess.mhsa_matmul_process((proj_mat, qkv_mat), qkv_list, proj_list)
        self.assertEqual(len(qkv_list), 1)
        self.assertEqual(len(qkv_list[0]), 3)
        self.assertEqual(proj_list[0], "proj")

    def test_mhsa_matmul_process_given_separate_qkv_wrong_input_count_when_called_then_returns_early(self):
        """测试分离QKV但inputs数量不等于1时直接返回"""
        proj_mat = MagicMock()
        proj_mat.node.out_features = 64
        qkv_mat = MagicMock()
        qkv_mat.node.out_features = 64
        qkv_mat.inputs = [MagicMock(), MagicMock()]  # 2个inputs
        qkv_list = []
        proj_list = []
        StructureProcess.mhsa_matmul_process((proj_mat, qkv_mat), qkv_list, proj_list)
        self.assertEqual(len(qkv_list), 0)

    def test_mhsa_matmul_process_given_separate_qkv_wrong_linear_count_when_called_then_returns_early(self):
        """测试分离QKV但LINEAR子节点数量不等于3时直接返回"""
        proj_mat = MagicMock()
        proj_mat.node.out_features = 64
        qkv_mat = MagicMock()
        qkv_mat.node.out_features = 64
        qkv_mat.inputs = [MagicMock()]
        q_item0 = MagicMock()
        q_item0.op_type = ModuleType.LINEAR
        q_item0.name_in_network = "q_proj"
        input_node = MagicMock()
        input_node.output_nodes = [q_item0]  # 只有1个
        qkv_mat.input_nodes = [input_node]
        qkv_list = []
        proj_list = []
        StructureProcess.mhsa_matmul_process((proj_mat, qkv_mat), qkv_list, proj_list)
        self.assertEqual(len(qkv_list), 0)

    def test_mhsa_matmul_process_given_non_matching_features_when_called_then_does_nothing(self):
        """测试features不匹配时不做任何操作"""
        proj_mat = MagicMock()
        proj_mat.node.out_features = 64
        qkv_mat = MagicMock()
        qkv_mat.node.out_features = 100  # 不匹配
        qkv_list = []
        proj_list = []
        StructureProcess.mhsa_matmul_process((proj_mat, qkv_mat), qkv_list, proj_list)
        self.assertEqual(len(qkv_list), 0)
        self.assertEqual(len(proj_list), 0)


class TestStructureProcessMhsaMatmulLnProcess(unittest.TestCase):
    """StructureProcess.mhsa_matmul_ln_process静态方法测试类"""

    def test_mhsa_matmul_ln_process_given_wrong_length_when_called_then_returns_early(self):
        """测试长度不等于2时直接返回"""
        qkv_list = []
        proj_list = []
        mhsa_ln_list = []
        StructureProcess.mhsa_matmul_ln_process((MagicMock(),), [], qkv_list, proj_list, mhsa_ln_list)
        self.assertEqual(len(qkv_list), 0)

    def test_mhsa_matmul_ln_process_given_fused_qkv_when_called_then_appends_with_ln(self):
        """测试融合QKV时同时添加ln"""
        proj_mat = MagicMock()
        proj_mat.node.out_features = 64
        proj_mat.name_in_network = "proj"
        qkv_mat = MagicMock()
        qkv_mat.node.out_features = 192
        qkv_mat.name_in_network = "qkv"
        ln_node = MagicMock()
        ln_node.name_in_network = "input_ln"
        qkv_list = []
        proj_list = []
        mhsa_ln_list = []
        StructureProcess.mhsa_matmul_ln_process((proj_mat, qkv_mat), [ln_node], qkv_list, proj_list, mhsa_ln_list)
        self.assertEqual(len(qkv_list), 1)
        self.assertEqual(proj_list[0], "proj")
        self.assertEqual(mhsa_ln_list[0], "input_ln")

    def test_mhsa_matmul_ln_process_given_separate_qkv_when_called_then_appends_with_ln(self):
        """测试分离QKV时同时添加ln"""
        proj_mat = MagicMock()
        proj_mat.node.out_features = 64
        proj_mat.name_in_network = "proj"
        qkv_mat = MagicMock()
        qkv_mat.node.out_features = 64
        qkv_mat.name_in_network = "qkv_fused"
        qkv_mat.inputs = [MagicMock()]
        q_item0 = MagicMock()
        q_item0.op_type = ModuleType.LINEAR
        q_item0.name_in_network = "q_proj"
        q_item1 = MagicMock()
        q_item1.op_type = ModuleType.LINEAR
        q_item1.name_in_network = "k_proj"
        q_item2 = MagicMock()
        q_item2.op_type = ModuleType.LINEAR
        q_item2.name_in_network = "v_proj"
        input_node = MagicMock()
        input_node.output_nodes = [q_item0, q_item1, q_item2]
        qkv_mat.input_nodes = [input_node]
        ln_node = MagicMock()
        ln_node.name_in_network = "input_ln"
        qkv_list = []
        proj_list = []
        mhsa_ln_list = []
        StructureProcess.mhsa_matmul_ln_process((proj_mat, qkv_mat), [ln_node], qkv_list, proj_list, mhsa_ln_list)
        self.assertEqual(len(qkv_list), 1)
        self.assertEqual(len(qkv_list[0]), 3)
        self.assertEqual(mhsa_ln_list[0], "input_ln")

    def test_mhsa_matmul_ln_process_given_wrong_input_count_when_called_then_returns_early(self):
        """测试分离QKV但inputs数量不等于1时直接返回"""
        proj_mat = MagicMock()
        proj_mat.node.out_features = 64
        qkv_mat = MagicMock()
        qkv_mat.node.out_features = 64
        qkv_mat.inputs = [MagicMock(), MagicMock()]
        qkv_list = []
        proj_list = []
        mhsa_ln_list = []
        StructureProcess.mhsa_matmul_ln_process((proj_mat, qkv_mat), [MagicMock()], qkv_list, proj_list, mhsa_ln_list)
        self.assertEqual(len(qkv_list), 0)

    def test_mhsa_matmul_ln_process_given_wrong_linear_count_when_called_then_returns_early(self):
        """测试分离QKV但LINEAR子节点数量不等于3时直接返回"""
        proj_mat = MagicMock()
        proj_mat.node.out_features = 64
        qkv_mat = MagicMock()
        qkv_mat.node.out_features = 64
        qkv_mat.inputs = [MagicMock()]
        q_item0 = MagicMock()
        q_item0.op_type = ModuleType.LINEAR
        input_node = MagicMock()
        input_node.output_nodes = [q_item0]
        qkv_mat.input_nodes = [input_node]
        qkv_list = []
        proj_list = []
        mhsa_ln_list = []
        StructureProcess.mhsa_matmul_ln_process((proj_mat, qkv_mat), [MagicMock()], qkv_list, proj_list, mhsa_ln_list)
        self.assertEqual(len(qkv_list), 0)

    def test_mhsa_matmul_ln_process_given_non_matching_features_when_called_then_does_nothing(self):
        """测试features不匹配时不做任何操作"""
        proj_mat = MagicMock()
        proj_mat.node.out_features = 64
        qkv_mat = MagicMock()
        qkv_mat.node.out_features = 100
        qkv_list = []
        proj_list = []
        mhsa_ln_list = []
        StructureProcess.mhsa_matmul_ln_process((proj_mat, qkv_mat), [MagicMock()], qkv_list, proj_list, mhsa_ln_list)
        self.assertEqual(len(qkv_list), 0)


if __name__ == '__main__':
    unittest.main()
