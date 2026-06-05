#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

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

try:
    import torch
    from PIL import Image
    from unittest.mock import patch
except ImportError:
    pass

try:
    from msmodelslim.model.internvl3_5.internvl_utils import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        _build_transform,
        _find_closest_aspect_ratio,
        _dynamic_preprocess,
        load_image,
    )

    _INTERNVL_UTILS_IMPORT_OK = True
except (ImportError, ModuleNotFoundError):
    _INTERNVL_UTILS_IMPORT_OK = False


# ==================== 常量测试 ====================
@unittest.skipUnless(_INTERNVL_UTILS_IMPORT_OK, "internvl3_5 utils dependencies (torchvision) not available")
class TestImagenetConstants(unittest.TestCase):
    """测试ImageNet归一化常量"""

    def test_imagenet_mean_when_accessed_then_is_tuple_of_three(self):
        """IMAGENET_MEAN-访问-应为三元素元组"""
        self.assertIsInstance(IMAGENET_MEAN, tuple)
        self.assertEqual(len(IMAGENET_MEAN), 3)

    def test_imagenet_std_when_accessed_then_is_tuple_of_three(self):
        """IMAGENET_STD-访问-应为三元素元组"""
        self.assertIsInstance(IMAGENET_STD, tuple)
        self.assertEqual(len(IMAGENET_STD), 3)

    def test_imagenet_mean_values_when_accessed_then_match_expected(self):
        """IMAGENET_MEAN-访问-值应匹配预期"""
        self.assertEqual(IMAGENET_MEAN, (0.485, 0.456, 0.406))

    def test_imagenet_std_values_when_accessed_then_match_expected(self):
        """IMAGENET_STD-访问-值应匹配预期"""
        self.assertEqual(IMAGENET_STD, (0.229, 0.224, 0.225))


# ==================== _build_transform 测试 ====================
@unittest.skipUnless(_INTERNVL_UTILS_IMPORT_OK, "internvl3_5 utils dependencies (torchvision) not available")
class TestBuildTransform(unittest.TestCase):
    """测试_build_transform函数"""

    def test_build_transform_when_called_then_return_compose(self):
        """_build_transform-调用-应返回Compose对象"""
        transform = _build_transform(448)
        self.assertIsNotNone(transform)
        self.assertTrue(hasattr(transform, 'transforms'))

    def test_build_transform_with_input_size_448_when_called_then_has_four_transforms(self):
        """_build_transform-传入448-应包含4个变换"""
        transform = _build_transform(448)
        self.assertEqual(len(transform.transforms), 4)

    def test_build_transform_with_rgb_image_when_applied_then_output_is_tensor(self):
        """_build_transform-应用于RGB图像-输出应为tensor"""
        transform = _build_transform(224)
        img = Image.new('RGB', (300, 300), color='red')
        result = transform(img)
        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(result.shape, (3, 224, 224))

    def test_build_transform_with_rgba_image_when_applied_then_convert_to_rgb(self):
        """_build_transform-应用于RGBA图像-应自动转换为RGB"""
        transform = _build_transform(224)
        img = Image.new('RGBA', (300, 300), color=(255, 0, 0, 128))
        result = transform(img)
        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(result.shape[0], 3)


# ==================== _find_closest_aspect_ratio 测试 ====================
@unittest.skipUnless(_INTERNVL_UTILS_IMPORT_OK, "internvl3_5 utils dependencies (torchvision) not available")
class TestFindClosestAspectRatio(unittest.TestCase):
    """测试_find_closest_aspect_ratio函数"""

    def test_find_closest_aspect_ratio_with_exact_match_when_called_then_return_exact(self):
        """_find_closest_aspect_ratio-精确匹配-应返回精确匹配的比率"""
        target_ratios = [(1, 1), (2, 1), (1, 2), (3, 1)]
        result = _find_closest_aspect_ratio(2.0, target_ratios, 800, 400, 448)
        self.assertEqual(result, (2, 1))

    def test_find_closest_aspect_ratio_with_closest_match_when_called_then_return_closest(self):
        """_find_closest_aspect_ratio-近似匹配-应返回最接近的比率"""
        target_ratios = [(1, 1), (2, 1), (3, 1)]
        result = _find_closest_aspect_ratio(1.8, target_ratios, 720, 400, 448)
        self.assertEqual(result, (2, 1))

    def test_find_closest_aspect_ratio_with_tie_when_called_then_prefer_larger_area(self):
        """_find_closest_aspect_ratio-平局时-应优先选择面积更大的比率"""
        target_ratios = [(1, 1), (2, 2)]
        result = _find_closest_aspect_ratio(1.0, target_ratios, 1000, 1000, 448)
        self.assertEqual(result, (2, 2))

    def test_find_closest_aspect_ratio_with_single_ratio_when_called_then_return_that(self):
        """_find_closest_aspect_ratio-单个候选-应返回该候选"""
        target_ratios = [(1, 1)]
        result = _find_closest_aspect_ratio(5.0, target_ratios, 2000, 400, 448)
        self.assertEqual(result, (1, 1))

    def test_find_closest_aspect_ratio_with_default_ratio_when_empty_ratios_then_return_1_1(self):
        """_find_closest_aspect_ratio-无候选时-应返回默认(1,1)"""
        result = _find_closest_aspect_ratio(2.0, [], 800, 400, 448)
        self.assertEqual(result, (1, 1))


# ==================== _dynamic_preprocess 测试 ====================
@unittest.skipUnless(_INTERNVL_UTILS_IMPORT_OK, "internvl3_5 utils dependencies (torchvision) not available")
class TestDynamicPreprocess(unittest.TestCase):
    """测试_dynamic_preprocess函数"""

    def test_dynamic_preprocess_with_square_image_when_called_then_return_single_block(self):
        """_dynamic_preprocess-正方形图像-应返回单个块"""
        img = Image.new('RGB', (448, 448), color='blue')
        result = _dynamic_preprocess(img, min_num=1, max_num=1, image_size=448)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].size, (448, 448))

    def test_dynamic_preprocess_with_wide_image_when_called_then_return_multiple_blocks(self):
        """_dynamic_preprocess-宽图像-应返回多个块"""
        img = Image.new('RGB', (896, 448), color='green')
        result = _dynamic_preprocess(img, min_num=1, max_num=12, image_size=448)
        self.assertGreaterEqual(len(result), 2)

    def test_dynamic_preprocess_with_thumbnail_when_multiple_blocks_then_append_thumbnail(self):
        """_dynamic_preprocess-多块且启用缩略图-应追加缩略图"""
        img = Image.new('RGB', (896, 448), color='red')
        result = _dynamic_preprocess(img, min_num=1, max_num=12, image_size=448, use_thumbnail=True)
        self.assertEqual(result[-1].size, (448, 448))

    def test_dynamic_preprocess_with_thumbnail_when_single_block_then_no_thumbnail(self):
        """_dynamic_preprocess-单块且启用缩略图-不应追加缩略图"""
        img = Image.new('RGB', (448, 448), color='red')
        result = _dynamic_preprocess(img, min_num=1, max_num=1, image_size=448, use_thumbnail=True)
        self.assertEqual(len(result), 1)

    def test_dynamic_preprocess_without_thumbnail_when_called_then_no_extra_block(self):
        """_dynamic_preprocess-不启用缩略图-不应有额外块"""
        img = Image.new('RGB', (896, 448), color='red')
        result = _dynamic_preprocess(img, min_num=1, max_num=12, image_size=448, use_thumbnail=False)
        for block in result:
            self.assertEqual(block.size, (448, 448))


# ==================== load_image 测试 ====================
@unittest.skipUnless(_INTERNVL_UTILS_IMPORT_OK, "internvl3_5 utils dependencies (torchvision) not available")
class TestLoadImage(unittest.TestCase):
    """测试load_image函数"""

    def test_load_image_with_valid_image_when_called_then_return_tensor(self):
        """load_image-有效图像文件-应返回tensor"""
        img = Image.new('RGB', (448, 448), color='red')
        with patch("msmodelslim.model.internvl3_5.internvl_utils.Image.open", return_value=img):
            with patch.object(img, "convert", return_value=img):
                result = load_image("dummy_path.jpg", input_size=448, max_num=1)
        self.assertIsInstance(result, torch.Tensor)

    def test_load_image_with_valid_image_when_called_then_shape_is_correct(self):
        """load_image-有效图像-输出形状应正确"""
        img = Image.new('RGB', (448, 448), color='red')
        with patch("msmodelslim.model.internvl3_5.internvl_utils.Image.open", return_value=img):
            with patch.object(img, "convert", return_value=img):
                result = load_image("dummy_path.jpg", input_size=448, max_num=1)
        self.assertEqual(result.dim(), 4)
        self.assertEqual(result.shape[1], 3)
        self.assertEqual(result.shape[2], 448)
        self.assertEqual(result.shape[3], 448)

    def test_load_image_with_wide_image_when_called_then_return_multiple_patches(self):
        """load_image-宽图像-应返回多个patch"""
        img = Image.new('RGB', (896, 448), color='blue')
        with patch("msmodelslim.model.internvl3_5.internvl_utils.Image.open", return_value=img):
            with patch.object(img, "convert", return_value=img):
                result = load_image("dummy_path.jpg", input_size=448, max_num=12)
        self.assertGreaterEqual(result.shape[0], 2)
