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
from unittest.mock import patch, MagicMock

import torch

from msmodelslim.pytorch.llm_ptq.anti_outlier.anti_outlier import (
    AntiOutlier,
    is_model_multimodal,
    STAT_KEY_MAX,
    STAT_KEY_MIN,
    STAT_KEY_SHIFT,
    STAT_KEY_THRESHOLD_CHANNEL,
    STAT_KEY_THRESHOLD_TENSOR,
    STAT_KEY_SMOOTH_SCALE,
    STAT_KEY_SMOOTH_SCALE_MASK,
    STAT_KEY_VARIANCE,
    TENSOR,
    SCALE_MIN_LLM,
)


class TestAntiOutlierConstants(unittest.TestCase):
    """AntiOutlier常量测试类"""

    def test_stat_keys_when_accessed_then_returns_correct_values(self):
        """测试统计key常量"""
        self.assertEqual(STAT_KEY_MAX, "max")
        self.assertEqual(STAT_KEY_MIN, "min")
        self.assertEqual(STAT_KEY_SHIFT, "shift")
        self.assertEqual(STAT_KEY_THRESHOLD_CHANNEL, "thres_c")
        self.assertEqual(STAT_KEY_THRESHOLD_TENSOR, "thres_t")
        self.assertEqual(STAT_KEY_SMOOTH_SCALE, "smooth_scale")
        self.assertEqual(STAT_KEY_SMOOTH_SCALE_MASK, "smooth_scale_mask")
        self.assertEqual(STAT_KEY_VARIANCE, "std")
        self.assertEqual(TENSOR, "tensor")

    def test_scale_min_llm_when_accessed_then_returns_small_value(self):
        """测试SCALE_MIN_LLM常量"""
        self.assertEqual(SCALE_MIN_LLM, 1e-5)


class TestAntiOutlierIsFlexEnabled(unittest.TestCase):
    """AntiOutlier.is_flex_enabled静态方法测试类"""

    def test_is_flex_enabled_given_both_set_when_called_then_returns_false(self):
        """测试alpha和beta都设置时返回False"""
        result = AntiOutlier.is_flex_enabled({"alpha": 0.5, "beta": 0.3})
        self.assertFalse(result)

    def test_is_flex_enabled_given_alpha_none_when_called_then_returns_true(self):
        """测试alpha为None时返回True"""
        result = AntiOutlier.is_flex_enabled({"alpha": None, "beta": 0.3})
        self.assertTrue(result)

    def test_is_flex_enabled_given_beta_none_when_called_then_returns_true(self):
        """测试beta为None时返回True"""
        result = AntiOutlier.is_flex_enabled({"alpha": 0.5, "beta": None})
        self.assertTrue(result)

    def test_is_flex_enabled_given_both_none_when_called_then_returns_true(self):
        """测试alpha和beta都为None时返回True"""
        result = AntiOutlier.is_flex_enabled({"alpha": None, "beta": None})
        self.assertTrue(result)


class TestAntiOutlierCheckAllNamesNotDisableAnti(unittest.TestCase):
    """AntiOutlier.check_all_names_not_disable_anti方法测试类"""

    def test_check_all_names_not_disable_anti_given_enabled_names_when_called_then_returns_true(self):
        """测试所有名称都不在禁用列表中返回True"""
        with patch.object(AntiOutlier, '__init__', lambda self, *a, **kw: None):
            ao = AntiOutlier.__new__(AntiOutlier)
            ao.cfg = MagicMock()
            ao.cfg.disable_anti_names = []
            self.assertTrue(ao.check_all_names_not_disable_anti(["layer1", "layer2"]))

    def test_check_all_names_not_disable_anti_given_disabled_name_when_called_then_returns_false(self):
        """测试存在禁用名称返回False"""
        with patch.object(AntiOutlier, '__init__', lambda self, *a, **kw: None):
            ao = AntiOutlier.__new__(AntiOutlier)
            ao.cfg = MagicMock()
            ao.cfg.disable_anti_names = ["layer1"]
            self.assertFalse(ao.check_all_names_not_disable_anti(["layer1", "layer2"]))

    def test_check_all_names_not_disable_anti_given_empty_names_when_called_then_returns_true(self):
        """测试空名称列表返回True"""
        with patch.object(AntiOutlier, '__init__', lambda self, *a, **kw: None):
            ao = AntiOutlier.__new__(AntiOutlier)
            ao.cfg = MagicMock()
            ao.cfg.disable_anti_names = ["layer1"]
            self.assertTrue(ao.check_all_names_not_disable_anti([]))


class TestAntiOutlierSaveModel(unittest.TestCase):
    """AntiOutlier.save_model方法测试类"""

    @patch('torch.save')
    def test_save_model_given_valid_path_when_called_then_calls_torch_save(self, mock_save):
        """测试保存模型调用torch.save"""
        with patch.object(AntiOutlier, '__init__', lambda self, *a, **kw: None):
            ao = AntiOutlier.__new__(AntiOutlier)
            ao.model = MagicMock()
            ao.save_model("/tmp/test_model.pt")
            mock_save.assert_called_once()


class TestIsModelMultimodal(unittest.TestCase):
    """is_model_multimodal函数测试类"""

    def test_is_model_multimodal_given_no_config_when_called_then_returns_false(self):
        """测试无config属性返回False"""
        model = MagicMock(spec=[])  # 无config
        self.assertFalse(is_model_multimodal(model))

    def test_is_model_multimodal_given_no_architectures_when_called_then_returns_false(self):
        """测试无architectures属性返回False"""
        model = MagicMock()
        del model.config.architectures
        self.assertFalse(is_model_multimodal(model))

    def test_is_model_multimodal_given_llava_when_called_then_returns_true(self):
        """测试Llava模型返回True"""
        model = MagicMock()
        model.config.architectures = ['LlavaForConditionalGeneration']
        self.assertTrue(is_model_multimodal(model))

    def test_is_model_multimodal_given_qwen_with_visual_when_called_then_returns_true(self):
        """测试QWen带visual返回True"""
        model = MagicMock()
        model.config.architectures = ['QWenLMHeadModel']
        model.config.visual = MagicMock()
        self.assertTrue(is_model_multimodal(model))

    def test_is_model_multimodal_given_qwen2vl_when_called_then_returns_true(self):
        """测试Qwen2VL返回True"""
        model = MagicMock()
        model.config.architectures = ['Qwen2VLForConditionalGeneration']
        self.assertTrue(is_model_multimodal(model))

    def test_is_model_multimodal_given_qwen25vl_when_called_then_returns_true(self):
        """测试Qwen2.5VL返回True"""
        model = MagicMock()
        model.config.architectures = ['Qwen2_5_VLForConditionalGeneration']
        self.assertTrue(is_model_multimodal(model))

    def test_is_model_multimodal_given_internvl_when_called_then_returns_true(self):
        """测试InternVL返回True"""
        model = MagicMock()
        model.config.architectures = ['InternVLChatModel']
        self.assertTrue(is_model_multimodal(model))

    def test_is_model_multimodal_given_unknown_arch_when_called_then_returns_false(self):
        """测试未知架构返回False"""
        model = MagicMock()
        model.config.architectures = ['UnknownModel']
        self.assertFalse(is_model_multimodal(model))


class TestAntiOutlierTransToDict(unittest.TestCase):
    """AntiOutlier.trans_to_dict方法测试类"""

    def test_trans_to_dict_given_two_elements_when_called_then_returns_dict_with_attention_mask(self):
        """测试两元素输入返回含attention_mask的字典"""
        with patch.object(AntiOutlier, '__init__', lambda self, *a, **kw: None):
            ao = AntiOutlier.__new__(AntiOutlier)
            data = (torch.randn(1, 10), torch.ones(1, 10))
            result = ao.trans_to_dict(data)
            self.assertIn('input_ids', result)
            self.assertIn('attention_mask', result)

    def test_trans_to_dict_given_one_element_when_called_then_returns_dict_without_attention_mask(self):
        """测试单元素输入返回不含attention_mask的字典"""
        with patch.object(AntiOutlier, '__init__', lambda self, *a, **kw: None):
            ao = AntiOutlier.__new__(AntiOutlier)
            data = (torch.randn(1, 10),)
            result = ao.trans_to_dict(data)
            self.assertIn('input_ids', result)
            self.assertNotIn('attention_mask', result)


class TestAntiOutlierStatTensor(unittest.TestCase):
    """AntiOutlier.stat_tensor方法测试类"""

    def test_stat_tensor_given_new_name_when_called_then_initializes_stats(self):
        """测试新名称初始化统计信息"""
        with patch.object(AntiOutlier, '__init__', lambda self, *a, **kw: None):
            ao = AntiOutlier.__new__(AntiOutlier)
            ao.cfg = MagicMock()
            ao.cfg.anti_method = "m2"
            ao.cfg.flex_config = {"alpha": 0.5, "beta": 0.3}

            act_stats = {}
            tensor = torch.randn(4, 64)
            ao.stat_tensor(act_stats, "test_layer", tensor)

            self.assertIn("test_layer", act_stats)
            self.assertIn(STAT_KEY_MAX, act_stats["test_layer"])
            self.assertIn(STAT_KEY_MIN, act_stats["test_layer"])
            self.assertIn(STAT_KEY_SHIFT, act_stats["test_layer"])
            self.assertIn(STAT_KEY_THRESHOLD_TENSOR, act_stats["test_layer"])

    def test_stat_tensor_given_existing_name_when_called_then_updates_stats(self):
        """测试已有名称更新统计信息"""
        with patch.object(AntiOutlier, '__init__', lambda self, *a, **kw: None):
            ao = AntiOutlier.__new__(AntiOutlier)
            ao.cfg = MagicMock()
            ao.cfg.anti_method = "m2"
            ao.cfg.flex_config = {"alpha": 0.5, "beta": 0.3}

            act_stats = {}
            tensor1 = torch.randn(4, 64)
            tensor2 = torch.randn(4, 64)
            ao.stat_tensor(act_stats, "test_layer", tensor1)
            ao.stat_tensor(act_stats, "test_layer", tensor2)

            self.assertIn("test_layer", act_stats)
            # max应该更新为两者的最大值
            expected_max = torch.max(torch.max(tensor1, dim=0)[0], torch.max(tensor2, dim=0)[0])
            self.assertTrue(torch.allclose(act_stats["test_layer"][STAT_KEY_MAX], expected_max))

    def test_stat_tensor_given_m6_method_when_called_then_buffers_tensors(self):
        """测试m6方法缓存tensor列表"""
        with patch.object(AntiOutlier, '__init__', lambda self, *a, **kw: None):
            ao = AntiOutlier.__new__(AntiOutlier)
            ao.cfg = MagicMock()
            ao.cfg.anti_method = "m6"
            ao.cfg.flex_config = {"alpha": None, "beta": None}

            act_stats = {}
            tensor = torch.randn(4, 64)
            ao.stat_tensor(act_stats, "test_layer", tensor)

            self.assertIn("test_layer", act_stats)
            self.assertIn(TENSOR, act_stats["test_layer"])
            self.assertIsInstance(act_stats["test_layer"][TENSOR], list)


if __name__ == '__main__':
    unittest.main()
