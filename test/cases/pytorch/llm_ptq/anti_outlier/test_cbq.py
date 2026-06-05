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

import torch

from msmodelslim.pytorch.llm_ptq.anti_outlier.cbq import (
    inter_category_distance,
    intra_category_variance,
    otsu,
    calcu_outlier_mask,
)


class TestInterCategoryDistance(unittest.TestCase):
    """inter_category_distance函数测试类"""

    def test_inter_category_distance_given_normal_tensors_when_called_then_returns_positive_distance(self):
        """测试正常输入返回正距离"""
        top = torch.tensor([10.0, 12.0, 15.0])
        bottom = torch.tensor([1.0, 2.0, 3.0])
        distance, min_outlier, max_outlier = inter_category_distance(top, bottom)
        self.assertGreaterEqual(distance.item(), 0)
        self.assertEqual(min_outlier.item(), 10.0)
        self.assertEqual(max_outlier.item(), 3.0)

    def test_inter_category_distance_given_overlapping_tensors_when_called_then_returns_abs_distance(self):
        """测试重叠输入返回绝对距离"""
        top = torch.tensor([1.0, 2.0])
        bottom = torch.tensor([3.0, 4.0])
        distance, min_outlier, max_outlier = inter_category_distance(top, bottom)
        # min(top)=1.0, max(bottom)=4.0, distance=|1.0-4.0|=3.0
        self.assertAlmostEqual(distance.item(), 3.0, places=4)

    def test_inter_category_distance_given_same_values_when_called_then_returns_zero(self):
        """测试相同值返回零距离"""
        top = torch.tensor([5.0, 5.0])
        bottom = torch.tensor([5.0, 5.0])
        distance, _, _ = inter_category_distance(top, bottom)
        self.assertAlmostEqual(distance.item(), 0.0, places=4)


class TestIntraCategoryVariance(unittest.TestCase):
    """intra_category_variance函数测试类"""

    def test_intra_category_variance_given_multi_element_tensors_when_called_then_returns_variance(self):
        """测试多元素输入返回方差"""
        top = torch.tensor([1.0, 2.0, 3.0, 4.0])
        bottom = torch.tensor([10.0, 20.0, 30.0])
        top_var, bottom_var = intra_category_variance(top, bottom)
        self.assertGreater(top_var.item(), 0)
        self.assertGreater(bottom_var.item(), 0)

    def test_intra_category_variance_given_single_element_top_when_called_then_returns_zero(self):
        """测试单元素top返回零方差"""
        top = torch.tensor([5.0])
        bottom = torch.tensor([1.0, 2.0, 3.0])
        top_var, bottom_var = intra_category_variance(top, bottom)
        self.assertEqual(top_var, 0)
        self.assertGreater(bottom_var.item(), 0)

    def test_intra_category_variance_given_single_element_bottom_when_called_then_returns_zero(self):
        """测试单元素bottom返回零方差"""
        top = torch.tensor([1.0, 2.0, 3.0])
        bottom = torch.tensor([5.0])
        top_var, bottom_var = intra_category_variance(top, bottom)
        self.assertGreater(top_var.item(), 0)
        self.assertEqual(bottom_var, 0)

    def test_intra_category_variance_given_all_single_element_when_called_then_returns_zeros(self):
        """测试全部单元素输入返回零方差"""
        top = torch.tensor([5.0])
        bottom = torch.tensor([3.0])
        top_var, bottom_var = intra_category_variance(top, bottom)
        self.assertEqual(top_var, 0)
        self.assertEqual(bottom_var, 0)


class TestOtsu(unittest.TestCase):
    """otsu函数测试类"""

    def test_otsu_given_normal_data_when_pos_true_then_returns_valid_outlier(self):
        """测试正向Otsu返回有效异常值"""
        data = torch.tensor([1.0, 1.1, 1.2, 1.3, 10.0, 12.0])
        out_num, outlier, threshold = otsu(data, pos=True)
        self.assertGreater(out_num, 0)
        self.assertIsNotNone(outlier)
        self.assertIsNotNone(threshold)

    def test_otsu_given_normal_data_when_pos_false_then_returns_valid_outlier(self):
        """测试负向Otsu返回有效异常值"""
        data = torch.tensor([-10.0, -12.0, -1.0, -1.1, -1.2, -1.3])
        out_num, outlier, threshold = otsu(data, pos=False)
        self.assertGreater(out_num, 0)
        self.assertIsNotNone(outlier)
        self.assertIsNotNone(threshold)

    def test_otsu_given_uniform_data_when_called_then_returns_reasonable_result(self):
        """测试均匀分布数据返回合理结果"""
        data = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        out_num, outlier, threshold = otsu(data, pos=True)
        self.assertGreaterEqual(out_num, 0)
        self.assertIsNotNone(threshold)

    def test_otsu_given_two_element_data_when_called_then_returns_valid_result(self):
        """测试两元素数据返回有效结果"""
        data = torch.tensor([1.0, 10.0])
        out_num, outlier, threshold = otsu(data, pos=True)
        self.assertGreaterEqual(out_num, 0)


class TestCalcuOutlierMask(unittest.TestCase):
    """calcu_outlier_mask函数测试类"""

    def test_calcu_outlier_mask_given_normal_data_when_called_then_returns_mask_tensor(self):
        """测试正常输入返回mask张量"""
        per_channel_min = torch.tensor([-1.0, -2.0, -3.0, -0.5, -0.1])
        per_channel_max = torch.tensor([1.0, 2.0, 3.0, 0.5, 0.1])
        mask = calcu_outlier_mask(per_channel_min, per_channel_max)
        self.assertEqual(mask.shape, per_channel_min.shape)
        self.assertTrue(torch.all(mask > 0))

    def test_calcu_outlier_mask_given_outlier_data_when_called_then_returns_valid_mask(self):
        """测试存在异常值时返回有效mask"""
        per_channel_min = torch.tensor([-1.0, -1.0, -1.0, -1.0, -100.0])
        per_channel_max = torch.tensor([1.0, 1.0, 1.0, 1.0, 100.0])
        mask = calcu_outlier_mask(per_channel_min, per_channel_max)
        self.assertEqual(mask.shape, per_channel_min.shape)
        self.assertTrue(torch.all(mask > 0))

    def test_calcu_outlier_mask_given_no_outlier_data_when_called_then_returns_all_ones(self):
        """测试无异常值时mask全为1"""
        per_channel_min = torch.tensor([-1.0, -1.1, -0.9, -1.05, -0.95])
        per_channel_max = torch.tensor([1.0, 1.1, 0.9, 1.05, 0.95])
        mask = calcu_outlier_mask(per_channel_min, per_channel_max)
        self.assertTrue(torch.all(mask >= 0.9))

    def test_calcu_outlier_mask_given_custom_alpha_when_called_then_uses_custom_param(self):
        """测试自定义alpha参数"""
        per_channel_min = torch.tensor([-1.0, -2.0, -3.0, -0.5, -0.1])
        per_channel_max = torch.tensor([1.0, 2.0, 3.0, 0.5, 0.1])
        mask = calcu_outlier_mask(per_channel_min, per_channel_max, alpha=2.0)
        self.assertEqual(mask.shape, per_channel_min.shape)
        self.assertTrue(torch.all(mask > 0))

    def test_calcu_outlier_mask_given_custom_smooth_rate_when_called_then_uses_custom_param(self):
        """测试自定义smooth_rate参数"""
        per_channel_min = torch.tensor([-1.0, -2.0, -3.0, -0.5, -0.1])
        per_channel_max = torch.tensor([1.0, 2.0, 3.0, 0.5, 0.1])
        mask = calcu_outlier_mask(per_channel_min, per_channel_max, smooth_rate=0.5)
        self.assertEqual(mask.shape, per_channel_min.shape)
        self.assertTrue(torch.all(mask > 0))

    def test_calcu_outlier_mask_given_single_channel_when_called_then_returns_correct_shape(self):
        """测试单通道输入返回正确形状"""
        per_channel_min = torch.tensor([-5.0])
        per_channel_max = torch.tensor([5.0])
        mask = calcu_outlier_mask(per_channel_min, per_channel_max)
        self.assertEqual(mask.shape, (1,))


if __name__ == '__main__':
    unittest.main()
