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
"""
msmodelslim.utils.validation.value 模块的单元测试
"""
from typing import Any, List

import pytest

from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.validation.value import (
    greater_than_zero,
    validate_normalized_value,
    is_string_list,
    non_empty_string, int_greater_than_zero,
    allow_empty_list, allow_empty_dict, at_least_one_key, in_range,
)


# ------------------------------ 测试 greater_than_zero ------------------------------
@pytest.mark.parametrize(
    "input_val, expect_return, should_raise",
    [
        (1.5, 1.5, False),
        (0.1, 0.1, False),
        (5, 5, False),
        (0.0, None, True),
        (-0.5, None, True),
        (-10, None, True),
    ],
    ids=[
        "float_1.5>0",
        "float_0.1>0",
        "int_5>0",
        "float_0.0=0",
        "float_-0.5<0",
        "int_-10<0",
    ],
)
def test_greater_than_zero(input_val: float, expect_return: float, should_raise: bool):
    """测试 greater_than_zero：验证输入是否大于 0"""
    if should_raise:
        # 捕获异常并验证错误信息、action
        with pytest.raises(SchemaValidateError) as exc_info:
            greater_than_zero(input_val)
        assert "value must be int/float/Decimal, and value need greater than 0" in str(exc_info.value)
        assert exc_info.value.action == "Please check the numeric value"
    else:
        # 验证正常返回值
        result = greater_than_zero(input_val)
        assert result == expect_return


@pytest.mark.parametrize(
    "input_val, expect_return, should_raise",
    [
        (5, 5, False),
        (1.5, None, True),
        (0, None, True),
        (-10, None, True),
    ],
    ids=[
        "int_5>0",
        "float_1.5>0",
        "int_0=0",
        "int_-10<0",
    ],
)
# ------------------------------ 测试 int_greater_than_zero ------------------------------
def test_int_greater_than_zero(input_val: float, expect_return: float, should_raise: bool):
    """测试 int_greater_than_zero：验证输入是否大于 0"""
    if should_raise:
        # 捕获异常并验证错误信息、action
        with pytest.raises(SchemaValidateError) as exc_info:
            int_greater_than_zero(input_val)
        assert "value must be int, and value need greater than 0" in str(exc_info.value)
        assert exc_info.value.action == "Please check the numeric value"
    else:
        # 验证正常返回值
        result = int_greater_than_zero(input_val)
        assert result == expect_return


# ------------------------------ 测试 validate_normalized_value ------------------------------
@pytest.mark.parametrize(
    "input_val, expect_return, should_raise, error_msg_keyword",
    [
        (None, None, False, ""),
        (0.5, 0.5, False, ""),
        (0.999, 0.999, False, ""),
        (0.001, 0.001, False, ""),
        ("0.5", None, True, "must be a float or None type"),
        (1, None, True, "must be a float or None type"),
        (True, None, True, "must be a float or None type"),
        (0.0, None, True, "must be in the range (0, 1)"),
        (1.0, None, True, "must be in the range (0, 1)"),
        (-0.1, None, True, "must be in the range (0, 1)"),
        (1.5, None, True, "must be in the range (0, 1)"),
    ],
    ids=[
        "input_None",
        "float_0.5_in_range",
        "float_0.999_near_1",
        "float_0.001_near_0",
        "str_0.5_type_err",
        "int_1_type_err",
        "bool_True_type_err",
        "float_0.0_out_range",
        "float_1.0_out_range",
        "float_-0.1_out_range",
        "float_1.5_out_range",
    ],
)
def test_validate_normalized_value(
        input_val: Any,
        expect_return: Any,
        should_raise: bool,
        error_msg_keyword: str,
):
    """测试 validate_normalized_value：验证输入是否为 None 或 (0,1) 区间的 float"""
    if should_raise:
        with pytest.raises(SchemaValidateError) as exc_info:
            validate_normalized_value(input_val)
        # 验证错误信息包含关键词，action 固定
        assert error_msg_keyword in str(exc_info.value)
    else:
        result = validate_normalized_value(input_val)
        assert result == expect_return


# ------------------------------ 测试 is_string_list ------------------------------
@pytest.mark.parametrize(
    "input_val, expect_return, should_raise, error_msg_keyword",
    [
        ([], [], False, ""),
        (["a", "b", "c"], ["a", "b", "c"], False, ""),
        (["123", "test", ""], ["123", "test", ""], False, ""),
        ("not a list", None, True, "must be a list type"),
        (123, None, True, "must be a list type"),
        (("a", "b"), None, True, "must be a list type"),
        (
                [1, "a", "b"],
                None,
                True,
                "all elements in the list must be string types",
        ),  # 含 int
        (
                ["a", True, "b"],
                None,
                True,
                "all elements in the list must be string types",
        ),  # 含 bool
        (
                ["a", 3.14, "b"],
                None,
                True,
                "all elements in the list must be string types",
        ),  # 含 float
        (
                ["a", None, "b"],
                None,
                True,
                "all elements in the list must be string types",
        ),  # 含 None
    ],
    ids=[
        "empty_list",
        "str_list_abc",
        "str_list_with_empty",
        "str_not_list",
        "int_not_list",
        "tuple_not_list",
        "list_with_int",
        "list_with_bool",
        "list_with_float",
        "list_with_None",
    ],
)
def test_is_string_list(
        input_val: Any,
        expect_return: List[str],
        should_raise: bool,
        error_msg_keyword: str,
):
    """测试 is_string_list：验证输入是否为列表且元素全为字符串"""
    if should_raise:
        with pytest.raises(SchemaValidateError) as exc_info:
            is_string_list(input_val)
        assert error_msg_keyword in str(exc_info.value)
        # 验证 action：根据错误类型匹配
        if "must be a list type" in error_msg_keyword:
            assert exc_info.value.action == "Please provide a list value"
        else:
            assert (
                    exc_info.value.action == "Please ensure all list elements are strings"
            )
    else:
        result = is_string_list(input_val)
        assert result == expect_return
        # 额外验证返回值类型（确保是 list）
        assert isinstance(result, list)
        # 验证列表元素全为 str（非空列表时）
        if len(result) > 0:
            assert all(isinstance(item, str) for item in result)


# ------------------------------ 测试 non_empty_string ------------------------------
@pytest.mark.parametrize(
    "input_val, field_name, expect_return, should_raise, msg_keyword, action_keyword",
    [
        ("hello", "value", "hello", False, "", ""),
        ("  spaced  ", "prompt", "  spaced  ", False, "", ""),
        (None, "prompt", None, True, "prompt must not be null",
         "Please provide a non-empty string for prompt"),
        ("", "value", None, True, "value must be a non-empty string",
         "Please provide a non-empty string for value"),
        ("   ", "name", None, True, "name must be a non-empty string",
         "Please provide a non-empty string for name"),
    ],
    ids=[
        "normal_string",
        "string_with_spaces_but_not_empty",
        "none_value",
        "empty_string",
        "whitespace_only",
    ],
)
def test_non_empty_string_validation(
        input_val: Any,
        field_name: str,
        expect_return: Any,
        should_raise: bool,
        msg_keyword: str,
        action_keyword: str,
):
    """测试 non_empty_string：验证字符串非 None 且去除空白后非空。"""
    if should_raise:
        with pytest.raises(SchemaValidateError) as exc_info:
            non_empty_string(input_val, field_name=field_name)
        assert msg_keyword in str(exc_info.value)
        assert exc_info.value.action == action_keyword
    else:
        result = non_empty_string(input_val, field_name=field_name)
        # 函数应返回原始字符串（不对内容进行 strip）
        assert result == expect_return


# ------------------------------ 测试 allow_empty_list ------------------------------
@pytest.mark.parametrize(
    "input_val, expect_return, should_raise, msg_keyword",
    [
        ([], [], False, ""),
        ([1, 2, 3], [1, 2, 3], False, ""),
        ("not a list", None, True, "must be a list type"),
        (123, None, True, "must be a list type"),
        (None, None, True, "must be a list type"),
    ],
    ids=[
        "empty_list",
        "non_empty_list",
        "string_not_list",
        "int_not_list",
        "None_not_list",
    ],
)
def test_allow_empty_list(input_val, expect_return, should_raise, msg_keyword):
    """测试 allow_empty_list：验证输入是否为列表类型，允许空列表"""
    if should_raise:
        with pytest.raises(SchemaValidateError) as exc_info:
            allow_empty_list(input_val)
        assert msg_keyword in str(exc_info.value)
    else:
        result = allow_empty_list(input_val)
        assert result == expect_return


# ------------------------------ 测试 allow_empty_dict ------------------------------
@pytest.mark.parametrize(
    "input_val, expect_return, should_raise, msg_keyword",
    [
        ({}, {}, False, ""),
        ({"a": 1}, {"a": 1}, False, ""),
        ("not a dict", None, True, "must be a dict type"),
        (123, None, True, "must be a dict type"),
        (None, None, True, "must be a dict type"),
        ([], None, True, "must be a dict type"),
    ],
    ids=[
        "empty_dict",
        "non_empty_dict",
        "string_not_dict",
        "int_not_dict",
        "None_not_dict",
        "list_not_dict",
    ],
)
def test_allow_empty_dict(input_val, expect_return, should_raise, msg_keyword):
    """测试 allow_empty_dict：验证输入是否为字典类型，允许空字典"""
    if should_raise:
        with pytest.raises(SchemaValidateError) as exc_info:
            allow_empty_dict(input_val)
        assert msg_keyword in str(exc_info.value)
    else:
        result = allow_empty_dict(input_val)
        assert result == expect_return


# ------------------------------ 测试 at_least_one_key ------------------------------
@pytest.mark.parametrize(
    "input_val, expect_return, should_raise, msg_keyword",
    [
        ({"a": 1}, {"a": 1}, False, ""),
        ({"x": "y", "z": 0}, {"x": "y", "z": 0}, False, ""),
        ({}, None, True, "must have at least one key-value pair"),
        ("not a dict", None, True, "must be a dict type"),
        (None, None, True, "must be a dict type"),
    ],
    ids=[
        "single_key",
        "multiple_keys",
        "empty_dict_fails",
        "string_not_dict",
        "None_not_dict",
    ],
)
def test_at_least_one_key(input_val, expect_return, should_raise, msg_keyword):
    """测试 at_least_one_key：验证字典至少包含一个键值对"""
    if should_raise:
        with pytest.raises(SchemaValidateError) as exc_info:
            at_least_one_key(input_val)
        assert msg_keyword in str(exc_info.value)
    else:
        result = at_least_one_key(input_val)
        assert result == expect_return


# ------------------------------ 测试 in_range ------------------------------
@pytest.mark.parametrize(
    "input_val, min_val, max_val, expect_return, should_raise, msg_keyword",
    [
        (5, 0, 10, 5, False, ""),
        (0, 0, 10, 0, False, ""),
        (10, 0, 10, 10, False, ""),
        (5, None, 10, 5, False, ""),
        (5, 0, None, 5, False, ""),
        (-1, 0, 10, None, True, "must be greater than or equal to 0"),
        (11, 0, 10, None, True, "must be less than or equal to 10"),
        ("5", 0, 10, None, True, "must be a number"),
        (None, 0, 10, None, True, "must be a number"),
        ([1], 0, 10, None, True, "must be a number"),
    ],
    ids=[
        "in_range",
        "at_min",
        "at_max",
        "no_min",
        "no_max",
        "below_min",
        "above_max",
        "string_type_error",
        "None_type_error",
        "list_type_error",
    ],
)
def test_in_range(input_val, min_val, max_val, expect_return, should_raise, msg_keyword):
    """测试 in_range：验证数值是否在指定范围内"""
    if should_raise:
        with pytest.raises(SchemaValidateError) as exc_info:
            in_range(input_val, min_val=min_val, max_val=max_val)
        assert msg_keyword in str(exc_info.value)
    else:
        result = in_range(input_val, min_val=min_val, max_val=max_val)
        assert result == expect_return
