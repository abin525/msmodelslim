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

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.llm_ptq_utils import (
    QuantType,
    WeightQuantMethod,
    QuantModelJsonDescription,
    SAVE_TYPE_LIST,
    SAVE_TYPE_NUMPY,
    SAVE_TYPE_SAFE_TENSOR,
    SAVE_TYPE_ASCENDV1,
)


class TestQuantTypeEnum(unittest.TestCase):
    """QuantType枚举测试类"""

    def test_enum_values_when_accessed_then_returns_correct_strings(self):
        """测试枚举值字符串对应"""
        self.assertEqual(QuantType.W8A8.value, "W8A8")
        self.assertEqual(QuantType.W8A16.value, "W8A16")
        self.assertEqual(QuantType.W4A16.value, "W4A16")
        self.assertEqual(QuantType.W8A8S.value, "W8A8S")
        self.assertEqual(QuantType.FLOAT.value, "FLOAT")
        self.assertEqual(QuantType.NF4.value, "NF4")
        self.assertEqual(QuantType.UNKNOWN.value, "UNKNOWN")
        self.assertEqual(QuantType.KV8.value, "C8")
        self.assertEqual(QuantType.FAQuant.value, "FAQuant")

    def test_save_type_constants_when_accessed_then_returns_correct_values(self):
        """测试保存类型常量"""
        self.assertEqual(SAVE_TYPE_NUMPY, "numpy")
        self.assertEqual(SAVE_TYPE_SAFE_TENSOR, "safe_tensor")
        self.assertEqual(SAVE_TYPE_ASCENDV1, "ascendV1")
        self.assertIn("numpy", SAVE_TYPE_LIST)
        self.assertIn("safe_tensor", SAVE_TYPE_LIST)
        self.assertIn("ascendV1", SAVE_TYPE_LIST)


class TestQuantTypeGetQuantType(unittest.TestCase):
    """QuantType.get_quant_type静态方法测试类"""

    def test_get_quant_type_given_w8a8_params_when_called_then_returns_w8a8(self):
        """测试W8A8参数返回W8A8"""
        params = {
            'w_bit': 8,
            'a_bit': 8,
            'w_method': 'MinMax',
            'is_sparse': False,
            'is_dynamic': False,
            'is_lowbit': False,
        }
        self.assertEqual(QuantType.get_quant_type(params), QuantType.W8A8)

    def test_get_quant_type_given_w8a16_params_when_called_then_returns_w8a16(self):
        """测试W8A16参数返回W8A16"""
        params = {
            'w_bit': 8,
            'a_bit': 16,
            'w_method': 'MinMax',
            'is_sparse': False,
            'is_dynamic': False,
            'is_lowbit': False,
        }
        self.assertEqual(QuantType.get_quant_type(params), QuantType.W8A16)

    def test_get_quant_type_given_w4a16_params_when_called_then_returns_w4a16(self):
        """测试W4A16参数返回W4A16"""
        params = {
            'w_bit': 4,
            'a_bit': 16,
            'w_method': 'MinMax',
            'is_sparse': False,
            'is_dynamic': False,
            'is_lowbit': False,
        }
        self.assertEqual(QuantType.get_quant_type(params), QuantType.W4A16)

    def test_get_quant_type_given_float_params_when_called_then_returns_float(self):
        """测试FLOAT参数返回FLOAT"""
        params = {
            'w_bit': 16,
            'a_bit': 16,
            'w_method': 'MinMax',
            'is_sparse': False,
            'is_dynamic': False,
            'is_lowbit': False,
        }
        self.assertEqual(QuantType.get_quant_type(params), QuantType.FLOAT)

    def test_get_quant_type_given_sparse_params_when_called_then_returns_w8a8s(self):
        """测试稀疏参数返回W8A8S"""
        params = {
            'w_bit': 8,
            'a_bit': 8,
            'w_method': 'MinMax',
            'is_sparse': True,
            'is_dynamic': False,
            'is_lowbit': False,
        }
        self.assertEqual(QuantType.get_quant_type(params), QuantType.W8A8S)

    def test_get_quant_type_given_dynamic_w8a8_params_when_called_then_returns_w8a8_dynamic(self):
        """测试动态W8A8参数返回W8A8_DYNAMIC"""
        params = {
            'w_bit': 8,
            'a_bit': 8,
            'w_method': 'MinMax',
            'is_sparse': False,
            'is_dynamic': True,
            'is_lowbit': False,
        }
        self.assertEqual(QuantType.get_quant_type(params), QuantType.W8A8_DYNAMIC)

    def test_get_quant_type_given_dynamic_w4a8_params_when_called_then_returns_w4a8_dynamic(self):
        """测试动态W4A8参数返回W4A8_DYNAMIC"""
        params = {
            'w_bit': 4,
            'a_bit': 8,
            'w_method': 'MinMax',
            'is_sparse': False,
            'is_dynamic': True,
            'is_lowbit': False,
        }
        self.assertEqual(QuantType.get_quant_type(params), QuantType.W4A8_DYNAMIC)

    def test_get_quant_type_given_unknown_params_when_called_then_returns_unknown(self):
        """测试未知参数返回UNKNOWN"""
        params = {
            'w_bit': 2,
            'a_bit': 2,
            'w_method': 'MinMax',
            'is_sparse': False,
            'is_dynamic': False,
            'is_lowbit': False,
        }
        self.assertEqual(QuantType.get_quant_type(params), QuantType.UNKNOWN)

    def test_get_quant_type_given_timestep_params_when_called_then_returns_w8a8_timestep(self):
        """测试时间步参数返回W8A8_TIMESTEP"""
        params = {
            'w_bit': 8,
            'a_bit': 8,
            'w_method': 'MinMax',
            'is_sparse': False,
            'is_dynamic': False,
            'is_lowbit': False,
            'is_timestep_quant': True,
        }
        self.assertEqual(QuantType.get_quant_type(params), QuantType.W8A8_TIMESTEP)


class TestQuantTypeIsValueInEnum(unittest.TestCase):
    """QuantType.is_value_in_enum静态方法测试类"""

    def test_is_value_in_enum_given_valid_value_when_called_then_returns_true(self):
        """测试有效值返回True"""
        self.assertTrue(QuantType.is_value_in_enum("W8A8"))
        self.assertTrue(QuantType.is_value_in_enum("W4A16"))
        self.assertTrue(QuantType.is_value_in_enum("UNKNOWN"))

    def test_is_value_in_enum_given_invalid_value_when_called_then_returns_false(self):
        """测试无效值返回False"""
        self.assertFalse(QuantType.is_value_in_enum("INVALID"))
        self.assertFalse(QuantType.is_value_in_enum("w8a8"))


class TestQuantTypeGetDynamicQuantType(unittest.TestCase):
    """QuantType.get_dynamic_quant_type静态方法测试类"""

    def test_get_dynamic_quant_type_given_w8a8_when_called_then_returns_w8a8_dynamic(self):
        """测试W8A8动态"""
        self.assertEqual(QuantType.get_dynamic_quant_type(8, 8), QuantType.W8A8_DYNAMIC)

    def test_get_dynamic_quant_type_given_w4a8_when_called_then_returns_w4a8_dynamic(self):
        """测试W4A8动态"""
        self.assertEqual(QuantType.get_dynamic_quant_type(4, 8), QuantType.W4A8_DYNAMIC)

    def test_get_dynamic_quant_type_given_w4a4_when_called_then_returns_w4a4_flatquant_dynamic(self):
        """测试W4A4动态"""
        self.assertEqual(QuantType.get_dynamic_quant_type(4, 4), QuantType.W4A4_FLATQUANT_DYNAMIC)

    def test_get_dynamic_quant_type_given_unknown_when_called_then_returns_unknown(self):
        """测试未知组合返回UNKNOWN"""
        self.assertEqual(QuantType.get_dynamic_quant_type(2, 2), QuantType.UNKNOWN)


class TestQuantTypeCheckInstance(unittest.TestCase):
    """QuantType.check_instance_of_enum静态方法测试类"""

    def test_check_instance_of_enum_given_valid_instance_when_called_then_passes(self):
        """测试有效实例不抛异常"""
        QuantType.check_instance_of_enum(QuantType.W8A8)

    def test_check_instance_of_enum_given_invalid_instance_when_called_then_raises_type_error(self):
        """测试无效实例抛出TypeError"""
        with self.assertRaises(TypeError):
            QuantType.check_instance_of_enum("W8A8")


class TestQuantTypeCheckDatafreeQuantType(unittest.TestCase):
    """QuantType.check_datafree_quant_type静态方法测试类"""

    def test_check_datafree_quant_type_given_supported_type_when_called_then_passes(self):
        """测试支持datafree的类型不抛异常"""
        QuantType.check_datafree_quant_type(QuantType.W8A16)
        QuantType.check_datafree_quant_type(QuantType.W4A16)
        QuantType.check_datafree_quant_type(QuantType.W8A8_DYNAMIC)

    def test_check_datafree_quant_type_given_unsupported_type_when_called_then_raises_value_error(self):
        """测试不支持datafree的类型抛出ValueError"""
        with self.assertRaises(ValueError):
            QuantType.check_datafree_quant_type(QuantType.W8A8)


class TestWeightQuantMethodEnum(unittest.TestCase):
    """WeightQuantMethod枚举测试类"""

    def test_enum_values_when_accessed_then_returns_correct_strings(self):
        """测试枚举值"""
        self.assertEqual(WeightQuantMethod.MinMax.value, "MinMax")
        self.assertEqual(WeightQuantMethod.GPTQ.value, "GPTQ")
        self.assertEqual(WeightQuantMethod.HQQ.value, "HQQ")
        self.assertEqual(WeightQuantMethod.NF.value, "NF")


class TestWeightQuantMethodGetWMethodConfig(unittest.TestCase):
    """WeightQuantMethod.get_wmethod_config静态方法测试类"""

    def test_get_wmethod_config_given_minmax_when_called_then_returns_default(self):
        """测试MinMax返回默认配置"""
        w_hessian, hqq = WeightQuantMethod.get_wmethod_config(WeightQuantMethod.MinMax)
        self.assertFalse(w_hessian)
        self.assertFalse(hqq)

    def test_get_wmethod_config_given_gptq_when_called_then_returns_hessian_true(self):
        """测试GPTQ返回hessian=True"""
        w_hessian, hqq = WeightQuantMethod.get_wmethod_config(WeightQuantMethod.GPTQ)
        self.assertTrue(w_hessian)
        self.assertFalse(hqq)

    def test_get_wmethod_config_given_hqq_when_called_then_returns_hqq_true(self):
        """测试HQQ返回hqq=True"""
        w_hessian, hqq = WeightQuantMethod.get_wmethod_config(WeightQuantMethod.HQQ)
        self.assertFalse(w_hessian)
        self.assertTrue(hqq)

    def test_get_wmethod_config_given_invalid_method_when_called_then_raises_value_error(self):
        """测试无效方法抛出ValueError"""
        with self.assertRaises(ValueError):
            WeightQuantMethod.get_wmethod_config("InvalidMethod")


class TestWeightQuantMethodCheckQuantType(unittest.TestCase):
    """WeightQuantMethod.check_quant_type静态方法测试类"""

    def test_check_quant_type_given_w8a8_minmax_when_called_then_passes(self):
        """测试W8A8+MinMax不抛异常"""
        WeightQuantMethod.check_quant_type(QuantType.W8A8, WeightQuantMethod.MinMax)

    def test_check_quant_type_given_w8a8_gptq_when_called_then_raises_value_error(self):
        """测试W8A8+GPTQ抛出ValueError"""
        with self.assertRaises(ValueError):
            WeightQuantMethod.check_quant_type(QuantType.W8A8, WeightQuantMethod.GPTQ)


class TestWeightQuantMethodCheckDatafreeWmethod(unittest.TestCase):
    """WeightQuantMethod.check_datafree_wmethod静态方法测试类"""

    def test_check_datafree_wmethod_given_minmax_when_called_then_passes(self):
        """测试MinMax支持datafree"""
        WeightQuantMethod.check_datafree_wmethod(WeightQuantMethod.MinMax)

    def test_check_datafree_wmethod_given_hqq_when_called_then_passes(self):
        """测试HQQ支持datafree"""
        WeightQuantMethod.check_datafree_wmethod(WeightQuantMethod.HQQ)

    def test_check_datafree_wmethod_given_gptq_when_called_then_raises_value_error(self):
        """测试GPTQ不支持datafree"""
        with self.assertRaises(ValueError):
            WeightQuantMethod.check_datafree_wmethod(WeightQuantMethod.GPTQ)


class TestQuantModelJsonDescriptionInit(unittest.TestCase):
    """QuantModelJsonDescription初始化测试类"""

    def test_init_given_valid_params_when_constructed_then_stores_model_type(self):
        """测试有效参数构造"""
        desc = QuantModelJsonDescription(QuantType.W8A8)
        self.assertEqual(desc.model_quant_type, QuantType.W8A8)
        self.assertIn("model_quant_type", desc.quant_model_description)

    def test_init_given_kvcache_quant_when_constructed_then_sets_kv_type(self):
        """测试KV cache量化"""
        desc = QuantModelJsonDescription(QuantType.W8A8, use_kvcache_quant=True)
        self.assertIn("kv_cache_type", desc.quant_model_description)

    def test_init_given_fa_quant_when_constructed_then_sets_fa_type(self):
        """测试FA量化"""
        desc = QuantModelJsonDescription(QuantType.W8A8, use_fa_quant=True)
        self.assertIn("fa_quant_type", desc.quant_model_description)

    def test_init_given_both_kvcache_and_fa_when_constructed_then_raises_value_error(self):
        """测试同时KV和FA量化抛出ValueError"""
        with self.assertRaises(ValueError) as cm:
            QuantModelJsonDescription(QuantType.W8A8, use_kvcache_quant=True, use_fa_quant=True)
        self.assertIn("cannot be quantized at the same time", str(cm.exception))

    def test_init_given_valid_version_when_constructed_then_stores_version(self):
        """测试有效版本号"""
        desc = QuantModelJsonDescription(QuantType.W8A8, version_name="1.0.0")
        self.assertEqual(desc.quant_model_description["version"], "1.0.0")

    def test_init_given_invalid_version_when_constructed_then_raises_value_error(self):
        """测试无效版本号抛出ValueError"""
        with self.assertRaises(ValueError):
            QuantModelJsonDescription(QuantType.W8A8, version_name="invalid")

    def test_init_given_group_size_without_version_when_constructed_then_ignores_group_size(self):
        """测试无版本号时忽略group_size"""
        desc = QuantModelJsonDescription(QuantType.W8A8, group_size=64)
        self.assertNotIn("group_size", desc.quant_model_description)

    def test_init_given_group_size_with_version_when_constructed_then_stores_group_size(self):
        """测试有版本号时存储group_size"""
        desc = QuantModelJsonDescription(QuantType.W8A8, version_name="1.0.0", group_size=64)
        self.assertEqual(desc.quant_model_description["group_size"], 64)

    def test_init_given_communication_quant_when_constructed_then_sets_reduce_type(self):
        """测试通信量化"""
        desc = QuantModelJsonDescription(QuantType.W8A8, enable_communication_quant=True)
        self.assertIn("reduce_quant_type", desc.quant_model_description)


class TestQuantModelJsonDescriptionCheckVersionFormat(unittest.TestCase):
    """QuantModelJsonDescription.check_version_format静态方法测试类"""

    def test_check_version_format_given_valid_version_when_called_then_passes(self):
        """测试有效版本号"""
        QuantModelJsonDescription.check_version_format("1.0.0")
        QuantModelJsonDescription.check_version_format("10.20.30")

    def test_check_version_format_given_none_when_called_then_passes(self):
        """测试None不抛异常"""
        QuantModelJsonDescription.check_version_format(None)

    def test_check_version_format_given_invalid_format_when_called_then_raises_value_error(self):
        """测试无效格式抛出ValueError"""
        with self.assertRaises(ValueError):
            QuantModelJsonDescription.check_version_format("1.0")

    def test_check_version_format_given_invalid_chars_when_called_then_raises_value_error(self):
        """测试无效字符抛出ValueError"""
        with self.assertRaises(ValueError):
            QuantModelJsonDescription.check_version_format("abc.def.ghi")


class TestQuantModelJsonDescriptionChangeWeightType(unittest.TestCase):
    """QuantModelJsonDescription.change_weight_type方法测试类"""

    def test_change_weight_type_given_valid_params_when_called_then_updates_description(self):
        """测试修改权重类型"""
        desc = QuantModelJsonDescription(QuantType.W8A8)
        desc.change_weight_type("layer.weight", QuantType.W8A16)
        self.assertEqual(desc.quant_model_description["layer.weight"], QuantType.W8A16)

    def test_change_weight_type_given_invalid_type_when_called_then_raises_type_error(self):
        """测试无效类型抛出TypeError"""
        desc = QuantModelJsonDescription(QuantType.W8A8)
        with self.assertRaises(TypeError):
            desc.change_weight_type("layer.weight", "W8A16")


class TestQuantModelJsonDescriptionRemoveWeight(unittest.TestCase):
    """QuantModelJsonDescription.remove_weight方法测试类"""

    def test_remove_weight_given_existing_weight_when_called_then_removes_it(self):
        """测试移除已存在的权重"""
        desc = QuantModelJsonDescription(QuantType.W8A8)
        desc.change_weight_type("layer.weight", QuantType.W8A16)
        desc.remove_weight("layer.weight")
        self.assertNotIn("layer.weight", desc.quant_model_description)

    def test_remove_weight_given_nonexistent_weight_when_called_then_passes(self):
        """测试移除不存在的权重不抛异常"""
        desc = QuantModelJsonDescription(QuantType.W8A8)
        desc.remove_weight("nonexistent.weight")


class TestQuantModelJsonDescriptionCheckDescription(unittest.TestCase):
    """QuantModelJsonDescription.check_description静态方法测试类"""

    def test_check_description_given_valid_dict_when_called_then_returns_dict(self):
        """测试有效字典返回字典"""
        desc = {"model_quant_type": "W8A8", "layer.weight": "W8A8"}
        result = QuantModelJsonDescription.check_description(quant_model_json_description=desc)
        self.assertEqual(result, desc)

    def test_check_description_given_empty_dict_when_called_then_raises_type_error(self):
        """测试空字典抛出TypeError（空dict为falsy，被视为未提供参数）"""
        with self.assertRaises(TypeError):
            QuantModelJsonDescription.check_description(quant_model_json_description={})

    def test_check_description_given_no_model_quant_type_when_called_then_raises_value_error(self):
        """测试缺少model_quant_type抛出ValueError"""
        desc = {"layer.weight": "W8A8"}
        with self.assertRaises(ValueError):
            QuantModelJsonDescription.check_description(quant_model_json_description=desc)

    def test_check_description_given_invalid_weight_type_when_called_then_raises_type_error(self):
        """测试无效权重类型抛出TypeError"""
        desc = {"model_quant_type": "W8A8", "layer.weight": "INVALID"}
        with self.assertRaises(TypeError):
            QuantModelJsonDescription.check_description(quant_model_json_description=desc)

    def test_check_description_given_non_dict_when_called_then_raises_type_error(self):
        """测试非字典抛出TypeError"""
        with self.assertRaises(TypeError):
            QuantModelJsonDescription.check_description(quant_model_json_description="not a dict")

    def test_check_description_given_no_args_when_called_then_raises_type_error(self):
        """测试无参数抛出TypeError"""
        with self.assertRaises(TypeError):
            QuantModelJsonDescription.check_description()


class TestQuantTypeGetQuantTypeExtended(unittest.TestCase):
    """QuantType.get_quant_type扩展测试类"""

    def test_get_quant_type_given_nf4_params_when_called_then_returns_nf4(self):
        """测试NF4参数返回NF4"""
        params = {
            'w_bit': 4,
            'a_bit': 16,
            'w_method': 'NF',
            'is_sparse': False,
            'is_dynamic': False,
            'is_lowbit': False,
        }
        self.assertEqual(QuantType.get_quant_type(params), QuantType.NF4)

    def test_get_quant_type_given_lowbit_w4a8_when_called_then_returns_w8a8s(self):
        """测试lowbit W4A8返回W8A8S"""
        params = {
            'w_bit': 4,
            'a_bit': 8,
            'w_method': 'MinMax',
            'is_sparse': False,
            'is_dynamic': False,
            'is_lowbit': True,
        }
        self.assertEqual(QuantType.get_quant_type(params), QuantType.W8A8S)


class TestQuantModelJsonDescriptionCheckSafetensor(unittest.TestCase):
    """QuantModelJsonDescription.check_safetensor静态方法测试类"""

    def test_check_safetensor_given_valid_dict_when_called_then_returns_dict(self):
        """测试有效字典返回字典"""
        safetensor = {"layer.weight": torch.randn(10, 10)}
        result = QuantModelJsonDescription.check_safetensor(quant_model_safetensor=safetensor)
        self.assertEqual(result, safetensor)

    def test_check_safetensor_given_non_dict_when_called_then_raises_type_error(self):
        """测试非字典抛出TypeError"""
        with self.assertRaises(TypeError):
            QuantModelJsonDescription.check_safetensor(quant_model_safetensor="not_a_dict")

    def test_check_safetensor_given_no_args_when_called_then_raises_type_error(self):
        """测试无参数抛出TypeError"""
        with self.assertRaises(TypeError):
            QuantModelJsonDescription.check_safetensor()

    def test_check_safetensor_given_non_tensor_value_when_called_then_raises_type_error(self):
        """测试非tensor值抛出TypeError"""
        safetensor = {"layer.weight": "not_a_tensor"}
        with self.assertRaises(TypeError):
            QuantModelJsonDescription.check_safetensor(quant_model_safetensor=safetensor)


class TestQuantModelJsonDescriptionCheckDescriptionMatch(unittest.TestCase):
    """QuantModelJsonDescription.check_description_match静态方法测试类"""

    def test_check_description_match_given_matching_keys_when_called_then_passes(self):
        """测试匹配的key不抛异常"""
        json_desc = {"model_quant_type": "W8A8", "layer.weight": "W8A8"}
        safetensor = {"layer.weight": torch.randn(10)}
        QuantModelJsonDescription.check_description_match(
            quant_model_json_description=json_desc,
            quant_model_safetensor=safetensor,
        )

    def test_check_description_match_given_mismatched_keys_when_called_then_raises_value_error(self):
        """测试不匹配的key抛出ValueError"""
        json_desc = {"model_quant_type": "W8A8"}
        safetensor = {"layer.weight": torch.randn(10)}
        with self.assertRaises(ValueError):
            QuantModelJsonDescription.check_description_match(
                quant_model_json_description=json_desc,
                quant_model_safetensor=safetensor,
            )


class TestQuantModelJsonDescriptionChangeGroupSize(unittest.TestCase):
    """QuantModelJsonDescription.change_group_size方法测试类"""

    def test_change_group_size_given_no_version_when_called_then_does_not_set_group_size(self):
        """测试无版本号时不设置group_size"""
        desc = QuantModelJsonDescription(QuantType.W8A8)
        desc.change_group_size(64)
        self.assertNotIn("group_size", desc.quant_model_description)

    def test_change_group_size_given_version_and_positive_size_when_called_then_sets_group_size(self):
        """测试有版本号和正group_size时设置"""
        desc = QuantModelJsonDescription(QuantType.W8A8, version_name="1.0.0")
        desc.change_group_size(128)
        self.assertEqual(desc.quant_model_description["group_size"], 128)

    def test_change_group_size_given_version_and_zero_size_when_called_then_does_not_set(self):
        """测试有版本号但group_size为0时不设置"""
        desc = QuantModelJsonDescription(QuantType.W8A8, version_name="1.0.0")
        desc.change_group_size(0)
        self.assertNotIn("group_size", desc.quant_model_description)


class TestWeightQuantMethodGetWMethodConfigExtended(unittest.TestCase):
    """WeightQuantMethod.get_wmethod_config扩展测试类"""

    def test_get_wmethod_config_given_nf_when_called_then_returns_defaults(self):
        """测试NF返回默认配置"""
        w_hessian, hqq = WeightQuantMethod.get_wmethod_config(WeightQuantMethod.NF)
        self.assertFalse(w_hessian)
        self.assertFalse(hqq)


class TestQuantModelJsonDescriptionCheckDescriptionExtended(unittest.TestCase):
    """QuantModelJsonDescription.check_description扩展测试类"""

    def test_check_description_given_valid_dict_with_metadata_when_called_then_skips_metadata(self):
        """测试包含metadata的字典跳过metadata校验"""
        desc = {"model_quant_type": "W8A8", "metadata": {"info": "test"}}
        result = QuantModelJsonDescription.check_description(quant_model_json_description=desc)
        self.assertIn("metadata", result)

    def test_check_description_given_valid_dict_with_version_when_called_then_skips_version(self):
        """测试包含version的字典跳过version校验"""
        desc = {"model_quant_type": "W8A8", "version": "1.0.0"}
        result = QuantModelJsonDescription.check_description(quant_model_json_description=desc)
        self.assertIn("version", result)


if __name__ == '__main__':
    unittest.main()
